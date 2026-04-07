"""
DynQ benchmark runner.

Runs QASMBench circuits using the dynQ hypervisor and records metrics.

Backend auto-routing
--------------------
Pass any backend name with --backend.  The runner auto-detects whether it is
an AWS Braket device or an IBM Quantum backend:

  Known Braket devices (case-insensitive): Ankaa-3, Ankaa-2, Aspen-M-3,
  SV1, dm1, TN1, IonQ Aria 1, IonQ Aria 2, IonQ Forte 1.

  For Braket: AWS credentials are read from the environment or from
  --profile / --region.  No IBM token required.

  For IBM:   token is read from --token / QISKIT_IBM_TOKEN / .env / token.txt.

Real-device vs simulator
------------------------
Braket backends always execute on the real device (or Braket simulator).
IBM backends support --realdevice (real hardware, async, use --fetchresult
later) or noise-simulator mode (default).
"""

import sys
import os
import time
import argparse
import random
import logging
from typing import List, Dict, Any, Optional
from datetime import datetime

# Force UTF-8 on Windows consoles (default GBK cannot encode ✓/→/⚠ etc.)
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

from qiskit import QuantumCircuit

# Add project root to path (parent of dynQ directory)
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from dynQ import DynQHypervisor
from dynQ.benchmarks.qasmbench_loader import load_qasmbench_circuits
from dynQ.quantum_simulator import QuantumSimulator
from dynQ.compiler.circuit_combiner import CircuitCombiner
from dynQ.compiler.qiskit_backend import BackendRunBatchJob


# ---------------------------------------------------------------------------
# Braket device detection
# ---------------------------------------------------------------------------

# Canonical lower-case names of known AWS Braket devices / simulators.
# Extend this set when new Braket devices are added.
_BRAKET_DEVICE_NAMES = {
    "ankaa-3", "ankaa-2", "aspen-m-3",
    "sv1", "dm1", "tn1",
    "ionq aria 1", "ionq aria 2", "ionq forte 1",
    "aquila",
}

# Maps lower-case CLI input → the canonical name expected by BraketProvider.get_backend().
# Braket's device API does case-sensitive matching, so "sv1" would fail; "SV1" succeeds.
_BRAKET_NAME_CANONICAL = {
    "ankaa-3":     "Ankaa-3",
    "ankaa-2":     "Ankaa-2",
    "aspen-m-3":   "Aspen-M-3",
    "sv1":         "SV1",
    "dm1":         "DM1",
    "tn1":         "TN1",
    "ionq aria 1": "IonQ Aria 1",
    "ionq aria 2": "IonQ Aria 2",
    "ionq forte 1":"IonQ Forte 1",
    "aquila":      "Aquila",
}


def _is_braket_backend(backend_name: str) -> bool:
    """Return True if backend_name looks like a Braket device."""
    return backend_name.lower() in _BRAKET_DEVICE_NAMES


def _canonical_braket_name(backend_name: str) -> str:
    """Return the canonical (correctly-cased) Braket device name."""
    return _BRAKET_NAME_CANONICAL.get(backend_name.lower(), backend_name)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_env_file(env_path: str) -> Dict[str, str]:
    """Load environment variables from a .env file."""
    env_vars = {}
    if os.path.exists(env_path):
        with open(env_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                if '=' in line:
                    key, value = line.split('=', 1)
                    key = key.strip()
                    value = value.strip()
                    if value.startswith('"') and value.endswith('"'):
                        value = value[1:-1]
                    elif value.startswith("'") and value.endswith("'"):
                        value = value[1:-1]
                    env_vars[key] = value
    return env_vars


class DualLogger:
    """Logger that outputs to both console and file."""

    def __init__(self, log_file: str):
        self.log_file = log_file
        os.makedirs(os.path.dirname(log_file) if os.path.dirname(log_file) else '.', exist_ok=True)

        self.logger = logging.getLogger('dynq_benchmark')
        self.logger.setLevel(logging.INFO)
        self.logger.handlers.clear()

        fh = logging.FileHandler(log_file, mode='a', encoding='utf-8')
        fh.setLevel(logging.INFO)
        fh.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
        self.logger.addHandler(fh)

        ch = logging.StreamHandler(sys.stdout)
        ch.setLevel(logging.INFO)
        ch.setFormatter(logging.Formatter('%(message)s'))
        self.logger.addHandler(ch)

        self.logger.propagate = False

    def info(self, message: str):    self.logger.info(message)
    def warning(self, message: str): self.logger.warning(message)
    def error(self, message: str):   self.logger.error(message)
    def print(self, message: str):   self.logger.info(message)


# ---------------------------------------------------------------------------
# IBM fetch-results helper (IBM-only path)
# ---------------------------------------------------------------------------

def fetch_real_device_results(
    output_dir: str,
    workload_id: int,
    token: str,
    backend_name: str = None,
    logger=None
):
    """
    Fetch results from previously submitted IBM Quantum jobs.

    This is the --fetchresult path and is IBM-specific.  Braket results
    are collected synchronously in run_dynq_benchmark() and do not need
    a separate fetch step.
    """
    import json
    from qiskit_ibm_runtime import QiskitRuntimeService, RuntimeEncoder, RuntimeDecoder

    log = logger.info if logger else print

    results_file = os.path.join(output_dir, f'benchmark_results_{workload_id}.json')
    dump_file = os.path.join(output_dir, f'bench_results_{workload_id}_dump.json')

    if not os.path.exists(results_file):
        log(f"Error: Results file not found: {results_file}")
        log("Please run the benchmark with --realdevice first to submit jobs.")
        sys.exit(1)

    log("\n" + "="*60)
    log("Backup/Restore Check")
    log("="*60)

    if os.path.exists(dump_file):
        log(f"✓ Found backup file: {os.path.basename(dump_file)}")
        log(f"  → Restoring original data from backup...")
        os.remove(results_file)
        import shutil
        shutil.copy2(dump_file, results_file)
        log(f"  ✓ Restored from backup successfully")
    else:
        log(f"✓ No backup found, creating backup...")
        import shutil
        shutil.copy2(results_file, dump_file)
        log(f"  ✓ Backup created successfully")

    with open(results_file, 'r') as f:
        data = json.load(f)

    submitted_jobs = data.get('jobs', [])
    if not submitted_jobs:
        log("No jobs found in results file.")
        sys.exit(1)

    jobs_to_fetch = []
    already_fetched = []
    for job_info in submitted_jobs:
        if 'circuit_results' in job_info and job_info['circuit_results']:
            already_fetched.append(job_info)
        else:
            jobs_to_fetch.append(job_info)

    log(f"\n{'='*60}")
    log("Fetching Real Device Results")
    log(f"{'='*60}")
    log(f"Found {len(submitted_jobs)} total jobs")
    log(f"  - Already fetched: {len(already_fetched)}")
    log(f"  - Need to fetch: {len(jobs_to_fetch)}")

    if not jobs_to_fetch:
        log("\n✓ All jobs already have results. Nothing to fetch.")
        return

    log(f"\nConnecting to IBM Quantum...")
    service = QiskitRuntimeService(channel="ibm_quantum_platform", token=token)
    log(f"✓ Connected")

    completed_jobs = list(already_fetched)
    failed_jobs = []

    for idx, job_info in enumerate(jobs_to_fetch):
        job_id = job_info['job_id']

        is_batch_number = isinstance(job_id, int) or (isinstance(job_id, str) and job_id.isdigit())
        if is_batch_number:
            log(f"  ⚠ Warning: job_id is a batch number ({job_id}), not an IBM job ID")
            failed_jobs.append({'job_id': str(job_id), 'error': 'Invalid job_id format'})
            continue

        if '_' in str(job_id) and 'batch_id' in job_info:
            original_job_id = job_info['batch_id']
            if isinstance(original_job_id, str) and not original_job_id.isdigit():
                job_id = original_job_id
                log(f"  → Using batch_id as original job ID: {job_id}")

        circuit_ids = job_info.get('circuit_ids', [])
        allocations_data = job_info.get('allocations', [])
        clbit_counts_saved = job_info.get('clbit_counts', None)

        log(f"\n[{idx+1}/{len(jobs_to_fetch)}] Fetching job: {job_id}")
        log(f"  Circuits: {len(circuit_ids)}")

        try:
            retrieved_job = service.job(job_id)
            job_status = retrieved_job.status()
            log(f"  Status: {job_status}")

            status_str = str(job_status)
            is_done = (
                status_str == "DONE" or
                status_str == "JobStatus.DONE" or
                (hasattr(job_status, 'name') and job_status.name == "DONE")
            )

            if not is_done:
                log(f"  ⚠ Job not completed yet. Skipping...")
                failed_jobs.append({'job_id': job_id, 'status': status_str, 'reason': 'Job not completed'})
                continue

            log(f"  → Retrieving results...")
            result = retrieved_job.result()

            if hasattr(result[0], 'data'):
                data_bin = result[0].data
                creg_names = sorted([attr for attr in dir(data_bin)
                                     if not attr.startswith('_') and hasattr(getattr(data_bin, attr), 'get_counts')])

                if not creg_names:
                    raise ValueError("No classical registers found in result data")

                log(f"  → Found {len(creg_names)} classical registers: {creg_names}")
                first_creg = creg_names[0]
                first_counts = getattr(data_bin, first_creg).get_counts()

                if len(creg_names) == 1:
                    combined_counts = first_counts
                else:
                    all_reg_counts = [getattr(data_bin, name).get_counts() for name in creg_names]
                    total_counts = [sum(counts.values()) for counts in all_reg_counts]
                    if len(set(total_counts)) != 1:
                        log(f"  ⚠ Warning: Registers have different shot counts: {total_counts}")

                    try:
                        bit_arrays = [getattr(data_bin, name) for name in creg_names]
                        num_shots = bit_arrays[0].num_shots
                        all_bitstrings = [ba.get_bitstrings() for ba in bit_arrays]
                        combined_counts = {}
                        for shot_idx in range(num_shots):
                            combined_bitstring = ''.join([
                                all_bitstrings[reg_idx][shot_idx]
                                for reg_idx in reversed(range(len(creg_names)))
                            ])
                            combined_counts[combined_bitstring] = combined_counts.get(combined_bitstring, 0) + 1
                        log(f"  ✓ Concatenated {len(creg_names)} registers")
                    except Exception as e:
                        log(f"  ✗ Error concatenating registers: {e} — using first register")
                        combined_counts = first_counts
            else:
                combined_counts = result[0].join_data().get_counts()

            log(f"  → Demultiplexing results...")
            backend = service.backend(retrieved_job.backend().name)
            combiner = CircuitCombiner(backend.num_qubits)

            if clbit_counts_saved:
                clbit_counts = clbit_counts_saved
            else:
                log(f"  ⚠ Warning: clbit_counts not saved, using fallback")
                clbit_counts = [len(alloc_dict.get('physical_qubits', []))
                                for alloc_dict in allocations_data]

            individual_results = combiner.demultiplex_results(combined_counts, clbit_counts)

            try:
                duration = retrieved_job.metrics().get('usage', {}).get('seconds', 0)
            except Exception:
                duration = 0

            for _, circuit_id, result_counts in zip(allocations_data, circuit_ids, individual_results):
                completed_jobs.append({
                    'job_id': f"{job_id}_{circuit_id}",
                    'circuit_ids': [circuit_id],
                    'circuit_results': [result_counts],
                    'submit_time': job_info.get('submit_time', time.time()),
                    'duration': duration / len(circuit_ids) if duration > 0 else 0,
                    'batch_id': job_id
                })

            log(f"  ✓ Results retrieved and demultiplexed")

        except Exception as e:
            log(f"  ✗ Error fetching job: {e}")
            import traceback
            traceback.print_exc()
            failed_jobs.append({'job_id': job_id, 'error': str(e)})

    log(f"\n{'='*60}")
    log("Saving Results")
    log(f"{'='*60}")

    if completed_jobs:
        data['jobs'] = completed_jobs
    total_circuits_with_results = sum(len(job.get('circuit_ids', [])) for job in completed_jobs)
    data['summary']['fetched_jobs'] = total_circuits_with_results
    data['summary']['failed_jobs'] = len(failed_jobs)
    data['fetch_time'] = time.time()

    if failed_jobs:
        data['failed_jobs'] = failed_jobs

    with open(results_file, 'w') as f:
        json.dump(data, f, indent=2)

    log(f"✓ Results saved to: {results_file}")
    log(f"  - Total circuits with results: {total_circuits_with_results}")
    if failed_jobs:
        log(f"  - Failed/Pending: {len(failed_jobs)} batch jobs")
        log(f"\nYou can run --fetchresult again later to retry pending jobs.")


# ---------------------------------------------------------------------------
# Results container
# ---------------------------------------------------------------------------

class BenchmarkResults:
    """Container for benchmark results and metrics."""

    def __init__(self, logger=None):
        self.start_time = None
        self.end_time = None
        self.total_circuits = 0
        self.allocated_circuits = 0
        self.failed_allocations = 0
        self.first_attempt_success = 0
        self.retry_success = 0
        self.final_failures = []
        self.execution_failures = []
        self.jobs = []
        self.job_times = []
        self.allocations = []
        self.atomic_units_info = {}
        self.logger = logger

    def record_allocation(self, allocation, is_retry=False):
        self.allocations.append(allocation.to_dict())
        self.allocated_circuits += 1
        if is_retry:
            self.retry_success += 1
        else:
            self.first_attempt_success += 1

    def record_failed_allocation(self, circuit_name):
        self.failed_allocations += 1
        log = self.logger.info if self.logger else print
        log(f"  ⚠ Failed to allocate: {circuit_name}")

    def record_final_failure(self, circuit_name, circuit_size, reason):
        self.final_failures.append({'name': circuit_name, 'size': circuit_size, 'reason': reason})
        log = self.logger.info if self.logger else print
        log(f"  ✗ Final failure: {circuit_name} (size={circuit_size}) - {reason}")

    def record_execution_failure(self, circuit_names, error_msg):
        for name in circuit_names:
            self.execution_failures.append({'name': name, 'error': error_msg})
        log = self.logger.info if self.logger else print
        log(f"  ✗ Execution failed for {len(circuit_names)} circuit(s): {error_msg}")

    def record_job(self, job, circuits_in_batch):
        self.jobs.append({
            'job_id': job.job_id(),
            'circuits_in_batch': circuits_in_batch,
            'submit_time': time.time()
        })

    def get_summary(self) -> Dict[str, Any]:
        total_time = (self.end_time - self.start_time) if self.end_time else 0
        executed_circuits = sum(len(j.get('circuit_ids', [])) for j in self.jobs)
        return {
            'total_circuits': self.total_circuits,
            'allocated_circuits': self.allocated_circuits,
            'executed_circuits': executed_circuits,
            'first_attempt_success': self.first_attempt_success,
            'retry_success': self.retry_success,
            'final_failures': len(self.final_failures),
            'execution_failures': len(self.execution_failures),
            'first_attempt_rate': self.first_attempt_success / self.total_circuits
                                  if self.total_circuits > 0 else 0,
            'final_success_rate': self.allocated_circuits / self.total_circuits
                                  if self.total_circuits > 0 else 0,
            'execution_success_rate': executed_circuits / self.total_circuits
                                      if self.total_circuits > 0 else 0,
            'retry_improvement': self.retry_success / self.total_circuits
                                 if self.total_circuits > 0 else 0,
            'total_jobs': len(self.jobs),
            'total_time_seconds': total_time,
            'atomic_units': self.atomic_units_info,
            'failure_details': self.final_failures,
            'execution_failure_details': self.execution_failures,
        }

    def save_to_file(self, filepath: str):
        import json
        data = {
            'summary': self.get_summary(),
            'allocations': self.allocations,
            'jobs': self.jobs,
            'start_time': self.start_time,
            'end_time': self.end_time,
        }
        if self.execution_failures:
            data['execution_failures'] = self.execution_failures
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
        log = self.logger.info if self.logger else print
        log(f"\n✓ Results saved to: {filepath}")


# ---------------------------------------------------------------------------
# Main benchmark function
# ---------------------------------------------------------------------------

def run_dynq_benchmark(
    backend,
    circuits: List[QuantumCircuit],
    circuit_names: List[str],
    output_dir: str,
    workload_id: int = 1,
    max_batch_size: int = 10,
    shots: int = 1024,
    discovery_params: Dict = None,
    use_real_device: bool = False,
    token: str = None,
    use_gpu: bool = False,
    logger=None,
    backend_name: str = None,
) -> BenchmarkResults:
    """
    Run dynQ benchmark on given circuits.

    Args:
        backend:           Qiskit backend (IBM or Braket).
        circuits:          List of circuits to run.
        circuit_names:     Names of circuits.
        output_dir:        Directory to save results.
        workload_id:       Workload identifier.
        max_batch_size:    Maximum circuits per batch.
        shots:             Number of measurement shots.
        discovery_params:  Parameters for atomic unit discovery.
        use_real_device:   Whether to submit to real hardware (IBM async path).
                           For Braket backends this is always True.
        token:             IBM Quantum token (not needed for Braket).
        use_gpu:           Use GPU for noise simulation (IBM simulator only).
        logger:            DualLogger instance.
    """
    log = logger.info if logger else print

    results = BenchmarkResults(logger=logger)
    results.total_circuits = len(circuits)
    results.start_time = time.time()

    log(f"\n{'='*60}")
    log(f"DynQ Benchmark - Workload {workload_id}")
    log(f"{'='*60}")
    log(f"Backend: {backend.name}")
    log(f"Execution mode: {'Real Device' if use_real_device else 'Noise Simulator'}")
    log(f"Total circuits: {len(circuits)}")
    log(f"Max batch size: {max_batch_size}")
    if not use_real_device:
        log(f"Simulation device: {'GPU' if use_gpu else 'CPU'}")

    # Initialize simulator if not using real device
    simulator = None
    if not use_real_device:
        log(f"\n{'='*60}")
        log("Initializing Noise Simulator")
        log(f"{'='*60}")
        _sim_name = backend_name or backend.name
        _cache_dir = "cache/backends"
        _cache_pkl = os.path.join(_cache_dir, f"{_sim_name}_backend_data.pkl")
        _output_pkl = os.path.join(output_dir, f"{_sim_name}_backend_data.pkl")
        if os.path.exists(_cache_pkl):
            _pkl_dir = _cache_dir
        elif os.path.exists(_output_pkl):
            _pkl_dir = output_dir
        else:
            _pkl_dir = _cache_dir  # download target
        log(f"Simulator pkl: {os.path.join(_pkl_dir, _sim_name + '_backend_data.pkl')}")
        simulator = QuantumSimulator(
            backend_name=_sim_name,
            token=token,
            pkl_dir=_pkl_dir,
            use_timestamp=False,
            device="GPU" if use_gpu else "CPU"
        )
        log("✓ Simulator initialized")

    # Initialize hypervisor
    log(f"\n{'='*60}")
    log("Phase 1: Discovering Atomic Units")
    log(f"{'='*60}")

    if discovery_params is None:
        discovery_params = {
            'method': 'louvain',
            'resolution': 1.0,
            'min_size': 3,
            'max_size': 20,
        }

    discovery_start = time.time()
    hypervisor = DynQHypervisor(
        backend,
        auto_discover=True,
        discovery_params=discovery_params
    )
    discovery_time = time.time() - discovery_start

    results.atomic_units_info = {
        'total_units': len(hypervisor.atomic_units),
        'discovery_time': discovery_time,
        'unit_sizes': [u.size for u in hypervisor.atomic_units],
        'unit_scores': [u.score for u in hypervisor.atomic_units],
    }

    log(f"✓ Discovered {len(hypervisor.atomic_units)} atomic units in {discovery_time:.2f}s")
    log(f"  Unit sizes: {results.atomic_units_info['unit_sizes']}")

    atomic_units_file = os.path.join(output_dir, f'atomic_units_{workload_id}.json')
    os.makedirs(output_dir, exist_ok=True)
    hypervisor.save_atomic_units(atomic_units_file)

    # Run benchmark in batches with retry mechanism
    log(f"\n{'='*60}")
    log("Allocating and Executing Circuits (with Retry)")
    log(f"{'='*60}")

    batch_num = 0
    i = 0
    failed_circuits_queue = []

    while i < len(circuits) or failed_circuits_queue:
        # Build batch: retry circuits + new circuits
        retry_circuits, retry_names, retry_indices, retry_ids = [], [], [], []
        if failed_circuits_queue:
            for _ in range(min(len(failed_circuits_queue), max_batch_size)):
                circ, name, orig_idx = failed_circuits_queue.pop(0)
                retry_circuits.append(circ)
                retry_names.append(name)
                retry_indices.append(orig_idx)
                retry_ids.append(f"{name}_{orig_idx}")

        remaining_slots = max_batch_size - len(retry_circuits)
        new_circuits = circuits[i:i + remaining_slots] if i < len(circuits) else []
        new_names = circuit_names[i:i + remaining_slots] if i < len(circuits) else []
        new_indices = list(range(i, min(i + remaining_slots, len(circuits))))
        new_ids = [f"{name}_{idx}" for idx, name in zip(new_indices, new_names)]

        batch_circuits = retry_circuits + new_circuits
        batch_names = retry_names + new_names
        batch_indices = retry_indices + new_indices
        batch_ids = retry_ids + new_ids
        is_retry = [True] * len(retry_circuits) + [False] * len(new_circuits)

        if not batch_circuits:
            break

        if retry_circuits:
            log(f"\nBatch {batch_num + 1}: {len(retry_circuits)} retries + {len(new_circuits)} new circuits")
        else:
            log(f"\nBatch {batch_num + 1}: Processing circuits {i+1}-{min(i+remaining_slots, len(circuits))}")

        allocations = hypervisor.allocate_batch(batch_circuits, program_ids=batch_ids)
        allocated_ids = {a.program_id for a in allocations}

        log(f"  ✓ Allocated {len(allocations)}/{len(batch_circuits)} circuits")

        for allocation in allocations:
            pid_index = batch_ids.index(allocation.program_id)
            results.record_allocation(allocation, is_retry=is_retry[pid_index])

        new_failures = []
        for pid, name, circuit, orig_idx in zip(batch_ids, batch_names, batch_circuits, batch_indices):
            if pid not in allocated_ids:
                failed_circuits_queue.append((circuit, name, orig_idx))
                new_failures.append(name)
                results.record_failed_allocation(name)

        if new_failures:
            log(f"  → {len(new_failures)} circuits will be retried in next batch")

        # Match circuits to allocations
        circuit_map = {pid: circ for pid, circ in zip(batch_ids, batch_circuits)}
        circuits_to_execute = []
        for alloc in allocations:
            if alloc.program_id in circuit_map:
                circuits_to_execute.append(circuit_map[alloc.program_id])
            else:
                log(f"  ⚠ Warning: No circuit found for allocation {alloc.program_id}")

        if allocations:
            try:
                if use_real_device:
                    log(f"  → Submitting job with {len(circuits_to_execute)} circuits…")
                    job = hypervisor.runner.run_combined(
                        circuits_to_execute,
                        allocations,
                        shots=shots
                    )
                    job_id = job.job_id()
                    log(f"  ✓ Job submitted: {job_id}")

                    if isinstance(job, BackendRunBatchJob):
                        # Braket: block and collect results immediately
                        log(f"  → Waiting for Braket task to complete…")
                        individual_results = job.result()
                        for alloc, result_counts in zip(allocations, individual_results):
                            results.jobs.append({
                                'job_id': f"{job_id}_{alloc.program_id}",
                                'circuit_ids': [alloc.program_id],
                                'circuit_results': [result_counts],
                                'submit_time': time.time(),
                                'duration': job.time_taken(),
                                'batch_id': job_id
                            })
                        log(f"  ✓ Results collected for batch {batch_num + 1}")
                    else:
                        # IBM: async — save tracking, fetch later with --fetchresult
                        clbit_counts = [circ.num_clbits for circ in circuits_to_execute]
                        job_tracking = {
                            'job_id': job_id,
                            'submit_time': time.time(),
                            'batch_id': batch_num + 1,
                            'num_circuits': len(circuits_to_execute),
                            'allocations': [alloc.to_dict() for alloc in allocations],
                            'circuit_ids': [alloc.program_id for alloc in allocations],
                            'clbit_counts': clbit_counts
                        }
                        results.jobs.append(job_tracking)
                        log(f"    - Job tracking saved. Use --fetchresult to retrieve results later.")

                else:
                    # Simulator execution
                    log(f"  → Running on noise simulator with {len(circuits_to_execute)} circuits...")

                    combiner = CircuitCombiner(hypervisor.backend.num_qubits)
                    combined_circuit, clbit_counts = combiner.combine_circuits(
                        circuits_to_execute,
                        allocations
                    )

                    active_qubits = sum(len(a.physical_qubits) for a in allocations)
                    log(f"  ℹ Combined Circuit Stats:")
                    log(f"    - Physical Width: {combined_circuit.num_qubits} qubits")
                    log(f"    - Active Qubits:  {active_qubits} qubits")
                    log(f"    - Circuit Depth:  {combined_circuit.depth()}")
                    log(f"    - Total Gates:    {combined_circuit.size()}")

                    sim_result = simulator.simulate(
                        combined_circuit,
                        mode="offline",
                        shots=shots,
                        optimization_level=1
                    )

                    combined_counts = sim_result.get_counts()
                    individual_results = combiner.demultiplex_results(combined_counts, clbit_counts)

                    sim_job_id = f"sim_batch_{batch_num + 1}"
                    for alloc, result in zip(allocations, individual_results):
                        results.jobs.append({
                            'job_id': f"{sim_job_id}_{alloc.program_id}",
                            'circuit_ids': [alloc.program_id],
                            'circuit_results': [result],
                            'submit_time': time.time(),
                            'duration': 0,
                            'batch_id': sim_job_id
                        })

                    log(f"  ✓ Simulation completed: {sim_job_id}")

            except Exception as e:
                log(f"  ✗ Error executing circuits: {e}")
                import traceback
                traceback.print_exc()
                failed_names = [alloc.program_id for alloc in allocations]
                results.record_execution_failure(failed_names, str(e))

        hypervisor.deallocate_all()
        i += len(new_circuits)
        batch_num += 1

    # Final retry round
    if failed_circuits_queue:
        log(f"\n{'='*60}")
        log(f"Final Retry Round: {len(failed_circuits_queue)} circuits")
        log(f"{'='*60}")

        final_retry_batches = []
        while failed_circuits_queue:
            final_batch_size = min(len(failed_circuits_queue), max_batch_size)
            final_batch, final_names, final_indices, final_ids = [], [], [], []
            for _ in range(final_batch_size):
                circ, name, orig_idx = failed_circuits_queue.pop(0)
                final_batch.append(circ)
                final_names.append(name)
                final_indices.append(orig_idx)
                final_ids.append(f"{name}_{orig_idx}")
            final_retry_batches.append((final_batch, final_names, final_indices, final_ids))

        for final_batch, final_names, final_indices, final_ids in final_retry_batches:
            log(f"\n  Attempting final retry for {len(final_batch)} circuits...")
            allocations = hypervisor.allocate_batch(final_batch, program_ids=final_ids)
            allocated_ids = {a.program_id for a in allocations}

            for allocation in allocations:
                results.record_allocation(allocation, is_retry=True)
                log(f"    ✓ Retry success: {final_names[final_ids.index(allocation.program_id)]}")

            max_unit_size = max([u.size for u in hypervisor.atomic_units]) if hypervisor.atomic_units else 0
            for pid, name, circuit, orig_idx in zip(final_ids, final_names, final_batch, final_indices):
                if pid not in allocated_ids:
                    reason = f"Circuit requires {circuit.num_qubits} qubits, largest atomic unit is {max_unit_size} qubits"
                    results.record_final_failure(name, circuit.num_qubits, reason)

            if allocations:
                try:
                    circuits_to_execute = [final_batch[final_ids.index(a.program_id)] for a in allocations]

                    if use_real_device:
                        log(f"  → Submitting final retry job with {len(circuits_to_execute)} circuits...")
                        job = hypervisor.runner.run_combined(circuits_to_execute, allocations, shots=shots)
                        job_id = job.job_id()
                        log(f"  ✓ Job submitted: {job_id}")

                        if isinstance(job, BackendRunBatchJob):
                            log(f"  → Waiting for Braket task to complete…")
                            individual_results = job.result()
                            for alloc, result_counts in zip(allocations, individual_results):
                                results.jobs.append({
                                    'job_id': f"{job_id}_{alloc.program_id}",
                                    'circuit_ids': [alloc.program_id],
                                    'circuit_results': [result_counts],
                                    'submit_time': time.time(),
                                    'duration': 0,
                                    'batch_id': job_id
                                })
                        else:
                            clbit_counts = [circ.num_clbits for circ in circuits_to_execute]
                            job_tracking = {
                                'job_id': job_id,
                                'submit_time': time.time(),
                                'batch_id': f'final_retry_{len(final_retry_batches)}',
                                'num_circuits': len(circuits_to_execute),
                                'allocations': [alloc.to_dict() for alloc in allocations],
                                'circuit_ids': [alloc.program_id for alloc in allocations],
                                'clbit_counts': clbit_counts
                            }
                            results.jobs.append(job_tracking)
                    else:
                        log(f"  → Running final retry on noise simulator...")
                        combiner = CircuitCombiner(hypervisor.backend.num_qubits)
                        combined_circuit, clbit_counts = combiner.combine_circuits(circuits_to_execute, allocations)
                        sim_result = simulator.simulate(combined_circuit, mode="offline", shots=shots, optimization_level=1)
                        combined_counts = sim_result.get_counts()
                        individual_results = combiner.demultiplex_results(combined_counts, clbit_counts)

                        sim_job_id = f"sim_final_retry_{len(final_retry_batches)}"
                        for alloc, result in zip(allocations, individual_results):
                            results.jobs.append({
                                'job_id': f"{sim_job_id}_{alloc.program_id}",
                                'circuit_ids': [alloc.program_id],
                                'circuit_results': [result],
                                'submit_time': time.time(),
                                'duration': 0,
                                'batch_id': sim_job_id
                            })
                        log(f"  ✓ Final retry simulation completed: {sim_job_id}")

                except Exception as e:
                    log(f"  ✗ Error executing final retry circuits: {e}")
                    import traceback
                    traceback.print_exc()
                    failed_names = [alloc.program_id for alloc in allocations]
                    results.record_execution_failure(failed_names, str(e))

            hypervisor.deallocate_all()

        log(f"\n  Final retry complete: {results.retry_success} circuits recovered")

    results.end_time = time.time()

    # Print summary
    log(f"\n{'='*60}")
    log("Benchmark Complete")
    log(f"{'='*60}")

    summary = results.get_summary()
    log(f"Total circuits: {summary['total_circuits']}")
    log(f"\nAllocation Statistics:")
    log(f"  - First attempt success: {summary['first_attempt_success']} ({summary['first_attempt_rate']:.1%})")
    log(f"  - Retry success: {summary['retry_success']} ({summary['retry_improvement']:.1%})")
    log(f"  - Final success rate: {summary['allocated_circuits']}/{summary['total_circuits']} ({summary['final_success_rate']:.1%})")
    log(f"  - Final failures: {summary['final_failures']} circuits")

    if summary['failure_details']:
        log(f"\nFailed Circuits (after all retries):")
        for failure in summary['failure_details']:
            log(f"  ✗ {failure['name']}: {failure['reason']}")

    log(f"\nExecution Statistics:")
    log(f"  - Circuits executed successfully: {summary['executed_circuits']} ({summary['execution_success_rate']:.1%})")
    log(f"  - Execution failures: {summary['execution_failures']} circuits")

    if summary['execution_failure_details']:
        log(f"\nExecution Failures:")
        for failure in summary['execution_failure_details']:
            log(f"  ✗ {failure['name']}: {failure['error']}")

    log(f"\nTotal jobs submitted: {summary['total_jobs']}")
    log(f"Total time: {summary['total_time_seconds']:.2f}s")

    results_file = os.path.join(output_dir, f'benchmark_results_{workload_id}.json')
    results.save_to_file(results_file)

    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    """Main benchmark runner."""
    parser = argparse.ArgumentParser(description='Run DynQ benchmark with QASMBench')
    parser.add_argument('--category', choices=['small', 'medium', 'all'],
                        help='Benchmark category (required unless --fetchresult)')
    parser.add_argument('--output-dir', required=True, help='Output directory for results')
    parser.add_argument('--workload-id', type=int, required=True, help='Workload ID')
    parser.add_argument('--qasmbench-path', default='../QASMBench',
                        help='Path to QASMBench directory')
    parser.add_argument('--backend', default='ibm_kingston',
                        help='Backend name (IBM or Braket, e.g. ibm_kingston or Ankaa-3)')
    parser.add_argument('--token', default=None,
                        help='IBM Quantum token (not needed for Braket)')
    parser.add_argument('--token-file', default=None,
                        help='Path to file containing IBM Quantum token')
    parser.add_argument('--max-batch-size', type=int, default=10,
                        help='Maximum circuits per batch')
    parser.add_argument('--shots', type=int, default=1024,
                        help='Number of measurement shots')
    parser.add_argument('--resolution', type=float, default=None,
                        help='Community detection resolution parameter. '
                             'Defaults to 0.3 for Braket QPUs (Ankaa-3 etc.) '
                             'whose high 2Q-gate error rate fragments communities '
                             'at the IBM-comparable default of 1.0. '
                             'IBM heavy-hex devices work well at 1.0.')
    parser.add_argument('--realdevice', action='store_true',
                        help='Use real quantum device (IBM: async, use --fetchresult later)')
    parser.add_argument('--gpu', action='store_true',
                        help='Use GPU for noise simulation (IBM simulator only)')
    parser.add_argument('--max-circuits', type=int, default=None,
                        help='Randomly sample N circuits from the loaded set (default: use all)')
    parser.add_argument('--repeat', type=int, default=1,
                        help='Repeat the workload N times (default: 1)')
    parser.add_argument('--fetchresult', action='store_true',
                        help='Fetch IBM results from previously submitted jobs')
    # Braket-specific
    parser.add_argument('--region', default=None,
                        help='AWS region (Braket only, overrides AWS_DEFAULT_REGION)')
    parser.add_argument('--profile', default=None,
                        help='AWS SSO/credential profile (Braket only, overrides AWS_PROFILE)')

    args = parser.parse_args()

    use_braket = _is_braket_backend(args.backend)

    # ---- Handle --fetchresult (IBM only) ----------------------------------
    if args.fetchresult:
        if use_braket:
            print("Error: --fetchresult is not needed for Braket backends.")
            print("  Braket results are collected synchronously during the benchmark run.")
            sys.exit(1)

        # Need token for IBM fetch
        token = _resolve_ibm_token(args)
        if not token:
            _token_error()

        log_file = os.path.join(args.output_dir,
                                f'fetchresult_{args.workload_id}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')
        logger = DualLogger(log_file)
        logger.info("Running in fetch result mode...")
        fetch_real_device_results(
            output_dir=args.output_dir,
            workload_id=args.workload_id,
            token=token,
            backend_name=args.backend,
            logger=logger
        )
        return 0

    # ---- Validate --category and QASMBench path (before connecting to backend)
    if not args.category:
        print("Error: --category is required for running benchmarks.")
        sys.exit(1)

    qasmbench_abs = os.path.abspath(args.qasmbench_path)
    category_dir = os.path.join(qasmbench_abs, args.category)
    if not os.path.isdir(qasmbench_abs):
        print(f"Error: QASMBench directory not found: {qasmbench_abs}")
        print(f"  Clone it with:")
        print(f"    git clone https://github.com/pnnl/QASMBench {qasmbench_abs}")
        print(f"  Or pass the correct path with --qasmbench-path <dir>")
        sys.exit(1)
    if not os.path.isdir(category_dir):
        print(f"Error: QASMBench category '{args.category}' not found in: {qasmbench_abs}")
        sys.exit(1)

    # ---- Connect to backend -----------------------------------------------
    if use_braket:
        backend = _connect_braket(args)
        use_real_device = True   # Braket always runs on real device / Braket simulator
        token = None
    else:
        use_real_device = args.realdevice
        token = _resolve_ibm_token(args)
        # Offline simulator path: check for cached pkl in output_dir first.
        # Mirrors the logic in run_baseline.py — if the pkl exists we can build
        # the AerSimulator (and supply topology to DynQHypervisor) without any
        # cloud connection.
        _cache_pkl  = os.path.join("cache/backends", f"{args.backend}_backend_data.pkl")
        _output_pkl = os.path.join(args.output_dir, f"{args.backend}_backend_data.pkl")
        if not use_real_device and os.path.exists(_cache_pkl):
            print(f"Found backend pkl: {_cache_pkl}")
            backend = _load_backend_from_pkl(_cache_pkl, use_gpu=args.gpu)
        elif not use_real_device and os.path.exists(_output_pkl):
            print(f"Found backend pkl: {_output_pkl}")
            backend = _load_backend_from_pkl(_output_pkl, use_gpu=args.gpu)
        else:
            if not token:
                _token_error()
            backend = _connect_ibm(args, token)

    # ---- Load circuits ----------------------------------------------------

    print(f"\nLoading {args.category} circuits from QASMBench...")
    _, circuits, names = load_qasmbench_circuits(
        qasmbench_path=args.qasmbench_path,
        category=args.category
    )
    print(f"✓ Loaded {len(circuits)} circuits")

    if len(circuits) == 0:
        print(f"Error: No circuits loaded from {category_dir}")
        print(f"  Directory exists but contains no *.qasm files matching the expected structure.")
        print(f"  Expected layout: {category_dir}/<circuit_name>/<circuit_name>.qasm")
        sys.exit(1)

    if args.max_circuits is not None and args.max_circuits < len(circuits):
        combined = list(zip(circuits, names))
        random.shuffle(combined)
        combined = combined[:args.max_circuits]
        circuits, names = zip(*combined)
        circuits, names = list(circuits), list(names)
        print(f"✓ Sampled {len(circuits)} circuits (--max-circuits {args.max_circuits})")

    if args.repeat > 1:
        print(f"\nRepeating workload {args.repeat} times and shuffling...")
        circuits = circuits * args.repeat
        names = names * args.repeat
        combined = list(zip(circuits, names))
        random.shuffle(combined)
        circuits, names = zip(*combined)
        circuits, names = list(circuits), list(names)
        print(f"✓ Workload expanded to {len(circuits)} circuits")

    # ---- Logging ----------------------------------------------------------
    mode_str = "realdevice" if use_real_device else "simulator"
    log_file = os.path.join(
        args.output_dir,
        f'dynq_{mode_str}_workload{args.workload_id}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'
    )
    logger = DualLogger(log_file)
    logger.info(f"DynQ Benchmark - Workload {args.workload_id}")
    logger.info(f"Backend: {args.backend}  Mode: {mode_str}")
    logger.info(f"Log file: {log_file}")
    logger.info(f"{'='*60}\n")

    # ---- Community-detection resolution -----------------------------------
    # IBM heavy-hex QPUs (Eagle/Heron/Falcon) have uniform low 2Q-gate error
    # (~0.001-0.015), so Louvain at resolution=1.0 finds large natural
    # communities (20-50 qubits) that the BFS splitter cleanly cuts to
    # max_size=20.
    #
    # Rigetti Ankaa-3 (and similar octagonal lattices) have a bimodal error
    # distribution: ~25% of couplers are near-broken (gate_error≈0.5) which
    # appear as very low-weight edges in the Louvain graph, fragmenting the
    # topology into many small communities at resolution=1.0.  Lowering the
    # resolution to 0.3 makes Louvain "look past" the broken couplers and
    # produces 4-6 communities of 13-26 qubits, comparable to IBM's ratio of
    # ~1 community per 26 qubits (Kingston: 6 × 20q for 156 qubits).
    if args.resolution is not None:
        resolution = args.resolution
    elif use_braket:
        resolution = 0.3   # Braket QPUs: noisy topology needs lower resolution
    else:
        resolution = 1.0   # IBM heavy-hex: standard resolution works well

    # ---- Run --------------------------------------------------------------
    discovery_params = {
        'method': 'louvain',
        'resolution': resolution,
        'min_size': 3,
        'max_size': 20,
    }

    run_dynq_benchmark(
        backend=backend,
        circuits=circuits,
        circuit_names=names,
        output_dir=args.output_dir,
        workload_id=args.workload_id,
        max_batch_size=args.max_batch_size,
        shots=args.shots,
        discovery_params=discovery_params,
        use_real_device=use_real_device,
        token=token,
        use_gpu=args.gpu,
        logger=logger,
        backend_name=args.backend,
    )

    print("\n✓ Benchmark complete!")
    return 0


# ---------------------------------------------------------------------------
# Backend connection helpers
# ---------------------------------------------------------------------------

def _connect_braket(args):
    """Connect to an AWS Braket backend."""
    if args.region:
        os.environ["AWS_DEFAULT_REGION"] = args.region
    if args.profile:
        os.environ["AWS_PROFILE"] = args.profile

    os.environ.setdefault("AWS_DEFAULT_REGION", "us-east-1")

    # Auto-refresh SSO credentials if expired
    try:
        from dynQ.utils.aws_sso import ensure_sso_login
        ensure_sso_login(profile=args.profile or os.environ.get("AWS_PROFILE"))
    except (RuntimeError, FileNotFoundError) as exc:
        print(f"Error: {exc}")
        sys.exit(1)

    try:
        from qiskit_braket_provider import BraketProvider
    except ImportError:
        print("Error: qiskit-braket-provider is not installed.")
        print("  Install with: pip install -e ./qiskit-braket-provider")
        sys.exit(1)

    canonical = _canonical_braket_name(args.backend)
    print(f"Connecting to AWS Braket backend '{canonical}'...")
    try:
        provider = BraketProvider()
        backend = provider.get_backend(canonical)
    except Exception as exc:
        print(f"Error: Could not connect to Braket backend '{canonical}': {exc}")
        sys.exit(1)
    reported = backend.num_qubits
    effective = reported
    try:
        labels = backend.qubit_labels
        if labels is not None and len(labels) >= effective:
            device_limit = effective
            while effective > 0 and labels[effective - 1] >= device_limit:
                effective -= 1
    except Exception:
        pass
    if effective < reported:
        print(f"✓ Connected to {backend.name}  (reported={reported}, usable={effective} qubits)")
    else:
        print(f"✓ Connected to {backend.name}  (qubits={reported})")
    return backend


def _load_backend_from_pkl(pkl_path: str, use_gpu: bool = False):
    """
    Build an AerSimulator from a saved backend pickle file.

    This allows noise-model simulation without an IBM cloud connection.
    The returned AerSimulator has coupling_map, target, and operation_names
    so it is compatible with HardwareGraph.from_qiskit_backend().
    """
    import pickle
    from qiskit_aer import AerSimulator

    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    backend_name = data["backend_name"]
    noise_model  = data["noise_model"]
    target       = data.get("target")
    coupling_map = data["coupling_map"]
    basis_gates  = data["basis_gates"]
    device       = "GPU" if use_gpu else "CPU"

    print(f"✓ Loaded pkl for {backend_name}  (timestamp: {data.get('saved_timestamp', 'N/A')})")

    if target:
        # Pass target directly — do NOT reconstruct AerBackendConfiguration with
        # coupling_map=get_edges(), because get_edges() only returns connected pairs
        # and the max edge index may be smaller than target.num_qubits, causing
        # AerSimulator to reject circuits with more qubits than that edge max.
        sim = AerSimulator(
            target=target,
            noise_model=noise_model,
            device=device,
        )
    else:
        sim = AerSimulator(
            noise_model=noise_model,
            coupling_map=coupling_map,
            basis_gates=list(basis_gates),
            device=device,
        )

    print(f"✓ AerSimulator built from pkl  ({sim.num_qubits} qubits, device={device})")
    return sim


def _connect_ibm(args, token: str):
    """Connect to an IBM Quantum backend."""
    from qiskit_ibm_runtime import QiskitRuntimeService
    print(f"Connecting to IBM Quantum backend '{args.backend}'...")
    service = QiskitRuntimeService(channel="ibm_quantum_platform", token=token)
    backend = service.backend(args.backend)
    print(f"✓ Connected to {backend.name}")
    return backend


def _resolve_ibm_token(args) -> Optional[str]:
    """Resolve IBM token from CLI / env / files."""
    token = args.token

    if not token:
        token = os.getenv('QISKIT_IBM_TOKEN')

    if not token and args.token_file:
        token_file_path = os.path.abspath(args.token_file)
        if os.path.exists(token_file_path):
            with open(token_file_path, 'r') as f:
                token = f.read().strip()
        else:
            print(f"Error: Token file not found: {token_file_path}")
            sys.exit(1)

    if not token:
        _root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        for fname in ['token.txt', '.ibm_token', 'ibm_token.txt', 'IBM_TOKEN']:
            p = os.path.join(_root, fname)
            if os.path.exists(p):
                with open(p, 'r') as f:
                    token = f.read().strip()
                if token:
                    break

    if not token:
        _root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        _dynq_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for env_file in [os.path.join(_root, '.env'), os.path.join(_dynq_dir, '.env')]:
            if os.path.exists(env_file):
                env_vars = load_env_file(env_file)
                token = (env_vars.get('QISKIT_IBM_TOKEN') or
                         env_vars.get('IBM_QUANTUM_TOKEN') or
                         env_vars.get('IBM_TOKEN') or
                         env_vars.get('TOKEN'))
                if token:
                    break

    return token


def _token_error():
    print("Error: IBM Quantum token required.")
    print("  Options:")
    print("  1. Set --token <token>")
    print("  2. Set --token-file <path>")
    print("  3. Set QISKIT_IBM_TOKEN environment variable")
    print("  4. Place token in .env file")
    print("  5. Place token in token.txt / .ibm_token in project root")
    sys.exit(1)


if __name__ == '__main__':
    sys.exit(main())
