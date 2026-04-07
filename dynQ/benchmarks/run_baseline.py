"""
Baseline runner.

Runs QASMBench circuits one by one on a real device or noise simulator,
without any hypervisor or circuit combining.
This provides a baseline for fidelity comparison.

Provider auto-detection
-----------------------
The backend name determines the provider automatically:
  - IBM Quantum  (ibm_kingston, ibm_fez, …)  → qiskit_ibm_runtime
  - AWS Braket   (Ankaa-3, SV1, …)            → qiskit_braket_provider

Real-device vs simulator
------------------------
  IBM:    --realdevice submits async jobs via SamplerV2; use --fetchresult
          to collect results after jobs complete.
          Without --realdevice, a local AerSimulator noise model is used.
  Braket: always executes on the real device / Braket managed simulator.
          Results are collected synchronously per circuit and checkpointed
          to disk after each one — no --fetchresult step required.
          (--fetchresult is still supported to retry interrupted runs.)
"""

import sys
import os
import time
import json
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

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from dynQ.benchmarks.qasmbench_loader import load_qasmbench_circuits
from dynQ.quantum_simulator import QuantumSimulator


# ---------------------------------------------------------------------------
# Braket device detection  (mirrors dynq_runner.py)
# ---------------------------------------------------------------------------

_BRAKET_DEVICE_NAMES = {
    "ankaa-3", "ankaa-2", "aspen-m-3",
    "sv1", "dm1", "tn1",
    "ionq aria 1", "ionq aria 2", "ionq forte 1",
    "aquila",
}

# Maps lower-case CLI input → the canonical name expected by BraketProvider.get_backend().
_BRAKET_NAME_CANONICAL = {
    "ankaa-3":      "Ankaa-3",
    "ankaa-2":      "Ankaa-2",
    "aspen-m-3":    "Aspen-M-3",
    "sv1":          "SV1",
    "dm1":          "DM1",
    "tn1":          "TN1",
    "ionq aria 1":  "IonQ Aria 1",
    "ionq aria 2":  "IonQ Aria 2",
    "ionq forte 1": "IonQ Forte 1",
    "aquila":       "Aquila",
}


def _is_braket_backend(backend_name: str) -> bool:
    """Return True if backend_name refers to an AWS Braket device."""
    return backend_name.lower() in _BRAKET_DEVICE_NAMES


def _canonical_braket_name(backend_name: str) -> str:
    """Return the correctly-cased Braket device name."""
    return _BRAKET_NAME_CANONICAL.get(backend_name.lower(), backend_name)


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

class DualLogger:
    """Logger that outputs to both console and file."""

    def __init__(self, log_file: str):
        self.log_file = log_file
        os.makedirs(os.path.dirname(log_file) if os.path.dirname(log_file) else '.', exist_ok=True)

        self.logger = logging.getLogger('baseline_benchmark')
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
# Credential helpers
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


def _resolve_ibm_token(args) -> Optional[str]:
    """Resolve IBM Quantum token from CLI / env / files."""
    token = getattr(args, 'token', None)

    if not token:
        token = os.getenv('QISKIT_IBM_TOKEN')

    if not token:
        token_file = getattr(args, 'token_file', None)
        if token_file:
            token_file_path = os.path.abspath(token_file)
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
    print("  4. Place token in .env file (QISKIT_IBM_TOKEN, IBM_QUANTUM_TOKEN, etc.)")
    print("  5. Place token in token.txt / .ibm_token in project root")
    sys.exit(1)


# ---------------------------------------------------------------------------
# Backend connection helpers
# ---------------------------------------------------------------------------

def _connect_braket(backend_name: str, profile: Optional[str] = None, region: Optional[str] = None):
    """
    Connect to an AWS Braket backend via qiskit-braket-provider.

    Sets AWS_PROFILE / AWS_DEFAULT_REGION from the supplied args (or existing
    environment), attempts SSO credential refresh if the helper is available,
    and returns a Qiskit-compatible backend object.
    """
    if region:
        os.environ["AWS_DEFAULT_REGION"] = region
    if profile:
        os.environ["AWS_PROFILE"] = profile
    os.environ.setdefault("AWS_DEFAULT_REGION", "us-east-1")

    # Auto-refresh SSO credentials if the helper is present
    try:
        from dynQ.utils.aws_sso import ensure_sso_login
        ensure_sso_login(profile=profile or os.environ.get("AWS_PROFILE"))
    except ImportError:
        pass  # helper not installed — proceed without refresh
    except (RuntimeError, FileNotFoundError) as exc:
        print(f"Error: {exc}")
        sys.exit(1)

    try:
        from qiskit_braket_provider import BraketProvider
    except ImportError:
        print("Error: qiskit-braket-provider is not installed.")
        print("  Install with: pip install -e ./qiskit-braket-provider")
        sys.exit(1)

    canonical = _canonical_braket_name(backend_name)
    print(f"Connecting to AWS Braket backend '{canonical}'...")
    try:
        provider = BraketProvider()
        backend = provider.get_backend(canonical)
    except Exception as exc:
        print(f"Error: Could not connect to Braket backend '{canonical}': {exc}")
        sys.exit(1)

    print(f"✓ Connected to {backend.name}  (qubits={backend.num_qubits})")
    return backend


def _connect_ibm(backend_name: str, token: str):
    """Connect to an IBM Quantum backend via QiskitRuntimeService."""
    from qiskit_ibm_runtime import QiskitRuntimeService
    print(f"Connecting to IBM Quantum backend '{backend_name}'...")
    service = QiskitRuntimeService(channel="ibm_quantum_platform", token=token)
    backend = service.backend(backend_name)
    print(f"✓ Connected to {backend.name}")
    return backend, service


# ---------------------------------------------------------------------------
# Fetch results  (IBM async path + Braket retry path)
# ---------------------------------------------------------------------------

def fetch_baseline_results(
    output_dir: str,
    token: Optional[str],
    aws_profile: Optional[str] = None,
    aws_region: Optional[str] = None,
    logger=None,
):
    """
    Fetch results from previously submitted baseline jobs.

    Reads baseline_results.json from output_dir, detects the provider for each
    pending job, retrieves results, and writes them back to the same file.

    IBM path:    QiskitRuntimeService.job(job_id) → SamplerV2 result
    Braket path: BraketProvider backend.retrieve_job(task_arn) → get_counts()

    For Braket, this function is normally not needed (results are collected
    synchronously in run_baseline).  It is provided as a recovery mechanism
    in case a run was interrupted before all results were saved.
    """
    log = logger.info if logger else print

    results_file = os.path.join(output_dir, "baseline_results.json")
    if not os.path.exists(results_file):
        log(f"Error: Results file not found: {results_file}")
        log("Please run the baseline benchmark first to submit jobs.")
        sys.exit(1)

    with open(results_file, 'r') as f:
        data = json.load(f)

    submitted_jobs = data.get('jobs', [])
    if not submitted_jobs:
        log("No jobs found in results file.")
        sys.exit(1)

    # Infer provider from summary (written by new code) or default to 'ibm'
    summary_provider = data.get('summary', {}).get('provider', 'ibm')
    summary_backend  = data.get('summary', {}).get('backend', '')

    # Partition jobs: already done / IBM pending / Braket pending
    already_done = []
    ibm_jobs     = []
    braket_jobs  = []

    for job_info in submitted_jobs:
        if job_info.get('circuit_results'):
            already_done.append(job_info)
            continue
        job_provider = job_info.get('provider', summary_provider)
        if job_provider == 'braket':
            braket_jobs.append(job_info)
        else:
            ibm_jobs.append(job_info)

    log(f"\n{'='*60}")
    log("Fetching Baseline Real Device Results")
    log(f"{'='*60}")
    log(f"Total jobs in file : {len(submitted_jobs)}")
    log(f"  Already complete : {len(already_done)}")
    log(f"  IBM pending      : {len(ibm_jobs)}")
    log(f"  Braket pending   : {len(braket_jobs)}")

    completed_jobs = list(already_done)
    failed_jobs    = []

    # ------------------------------------------------------------------
    # IBM path
    # ------------------------------------------------------------------
    if ibm_jobs:
        if not token:
            log("Error: IBM Quantum token required for fetching IBM jobs.")
            _token_error()

        log(f"\nConnecting to IBM Quantum...")
        from qiskit_ibm_runtime import QiskitRuntimeService
        service = QiskitRuntimeService(channel="ibm_quantum_platform", token=token)
        log(f"✓ Connected")

        for idx, job_info in enumerate(ibm_jobs):
            job_id     = job_info['job_id']
            circuit_id = job_info.get('circuit_ids', ['unknown'])[0]

            log(f"\n[IBM {idx+1}/{len(ibm_jobs)}] Fetching job: {job_id}")
            log(f"  Circuit: {circuit_id}")

            try:
                retrieved_job = service.job(job_id)
                job_status    = retrieved_job.status()
                log(f"  Status: {job_status}")

                status_str = str(job_status)
                is_done = (
                    status_str == "DONE" or
                    status_str == "JobStatus.DONE" or
                    (hasattr(job_status, 'name') and job_status.name == "DONE")
                )
                if not is_done:
                    log(f"  ⚠ Job not completed yet. Skipping...")
                    failed_jobs.append({
                        'job_id': job_id, 'circuit_id': circuit_id,
                        'provider': 'ibm',
                        'status': status_str, 'reason': 'Job not completed',
                    })
                    continue

                log(f"  → Retrieving results...")
                result = retrieved_job.result()

                # IBM SamplerV2 result format
                if hasattr(result[0], 'data'):
                    data_bin   = result[0].data
                    creg_names = [
                        attr for attr in dir(data_bin)
                        if not attr.startswith('_')
                        and hasattr(getattr(data_bin, attr), 'get_counts')
                    ]
                    if not creg_names:
                        log(f"  ⚠ No classical registers found, trying join_data()")
                        counts = result[0].join_data().get_counts()
                    else:
                        creg_name  = creg_names[0]
                        log(f"  → Classical register: {creg_name}")
                        bit_array  = getattr(data_bin, creg_name)
                        bitstrings = bit_array.get_bitstrings()
                        counts = {}
                        for bs in bitstrings:
                            counts[bs] = counts.get(bs, 0) + 1
                        log(f"  → {len(counts)} unique outcomes")
                else:
                    counts = result[0].join_data().get_counts()

                try:
                    duration = retrieved_job.metrics().get('usage', {}).get('seconds', 0)
                except Exception:
                    duration = 0

                completed_jobs.append({
                    'job_id':         job_id,
                    'circuit_ids':    [circuit_id],
                    'circuit_results':[counts],
                    'submit_time':    job_info.get('submit_time', time.time()),
                    'duration':       duration,
                    'provider':       'ibm',
                })
                log(f"  ✓ Results retrieved  (duration={duration:.2f}s)")

            except Exception as e:
                log(f"  ✗ Error fetching job: {e}")
                import traceback
                traceback.print_exc()
                failed_jobs.append({'job_id': job_id, 'circuit_id': circuit_id,
                                    'provider': 'ibm', 'error': str(e)})

    # ------------------------------------------------------------------
    # Braket path
    # ------------------------------------------------------------------
    if braket_jobs:
        # Reconnect to the same backend used during submission
        braket_backend_name = summary_backend if _is_braket_backend(summary_backend) else "Ankaa-3"
        backend = _connect_braket(braket_backend_name, profile=aws_profile, region=aws_region)

        for idx, job_info in enumerate(braket_jobs):
            task_arn   = job_info['job_id']
            circuit_id = job_info.get('circuit_ids', ['unknown'])[0]

            log(f"\n[Braket {idx+1}/{len(braket_jobs)}] Fetching task: {task_arn}")
            log(f"  Circuit: {circuit_id}")

            try:
                retrieved  = backend.retrieve_job(task_arn)
                job_status = retrieved.status()
                log(f"  Status: {job_status}")

                # qiskit-braket-provider returns a JobStatus enum or string
                status_str = str(job_status).upper()
                is_done = (
                    'DONE' in status_str or
                    'COMPLETED' in status_str or
                    status_str == 'JOBSTATUS.DONE'
                )
                if not is_done:
                    log(f"  ⚠ Task not completed yet. Skipping...")
                    failed_jobs.append({
                        'job_id': task_arn, 'circuit_id': circuit_id,
                        'provider': 'braket',
                        'status': status_str, 'reason': 'Task not completed',
                    })
                    continue

                log(f"  → Retrieving results...")
                counts = retrieved.result().get_counts()
                # qiskit-braket-provider may return list for multi-experiment jobs
                if isinstance(counts, list):
                    counts = counts[0]

                log(f"  → {len(counts)} unique outcomes")

                completed_jobs.append({
                    'job_id':          task_arn,
                    'circuit_ids':     [circuit_id],
                    'circuit_results': [counts],
                    'submit_time':     job_info.get('submit_time', time.time()),
                    'duration':        0,
                    'provider':        'braket',
                })
                log(f"  ✓ Results retrieved")

            except Exception as e:
                log(f"  ✗ Error fetching task: {e}")
                import traceback
                traceback.print_exc()
                failed_jobs.append({'job_id': task_arn, 'circuit_id': circuit_id,
                                    'provider': 'braket', 'error': str(e)})

    # ------------------------------------------------------------------
    # Save updated file
    # ------------------------------------------------------------------
    log(f"\n{'='*60}")
    log("Saving Results")
    log(f"{'='*60}")

    if completed_jobs:
        data['jobs'] = completed_jobs
        log(f"✓ Updated {len(completed_jobs)} jobs with results")
    else:
        log(f"⚠ No new results fetched. Original tracking info preserved for retry.")

    data['summary']['fetched_jobs'] = len(completed_jobs)
    data['summary']['failed_jobs']  = len(failed_jobs)
    data['fetch_time'] = time.time()
    if failed_jobs:
        data['failed_jobs'] = failed_jobs

    with open(results_file, 'w') as f:
        json.dump(data, f, indent=2)

    log(f"✓ Results saved to: {results_file}")
    log(f"  - Successfully fetched : {len(completed_jobs)} circuits")
    if failed_jobs:
        log(f"  - Failed/Pending       : {len(failed_jobs)} jobs")
        log(f"\nFailed/Pending jobs:")
        for job in failed_jobs:
            log(f"  - {job['job_id']} ({job.get('circuit_id', 'unknown')}): "
                f"{job.get('status', job.get('error', 'Unknown'))}")
        log(f"\nRun --fetchresult again later to retry pending jobs.")


# ---------------------------------------------------------------------------
# Main execution function
# ---------------------------------------------------------------------------

def run_baseline(
    backend_name: str,
    circuits: List[Any],
    names: List[str],
    output_dir: str,
    shots: int = 1024,
    use_gpu: bool = False,
    token: Optional[str] = None,
    use_real_device: bool = False,
    aws_profile: Optional[str] = None,
    aws_region: Optional[str] = None,
    logger=None,
):
    """
    Run baseline execution (no hypervisor) — one circuit at a time.

    Execution paths
    ---------------
    IBM noise simulator  (use_real_device=False, IBM backend name):
        AerSimulator with noise model loaded from saved pickle.
        Results are available immediately.

    IBM real device      (use_real_device=True,  IBM backend name):
        SamplerV2 async submission; job IDs recorded for --fetchresult.
        Results collected separately via --fetchresult.

    Braket               (backend_name is a Braket device, e.g. "Ankaa-3"):
        BraketProvider.get_backend() → backend.run() per circuit.
        Results collected synchronously after each task completes.
        Progress is checkpointed to disk after every circuit.
        --fetchresult is not required (but available for interrupted runs).
    """
    log = logger.info if logger else print

    is_braket      = _is_braket_backend(backend_name)
    provider_label = 'braket' if is_braket else 'ibm'

    log(f"\n{'='*60}")
    log(f"Baseline Execution (No Hypervisor)")
    log(f"{'='*60}")
    log(f"Backend  : {backend_name}")
    if is_braket:
        log(f"Provider : AWS Braket")
        log(f"Mode     : Real device / managed simulator (synchronous)")
    else:
        log(f"Provider : IBM Quantum")
        log(f"Mode     : {'Real Device (async)' if use_real_device else 'Noise Simulator'}")
        if not use_real_device:
            log(f"Device   : {'GPU' if use_gpu else 'CPU'}")
    log(f"Circuits : {len(circuits)}")
    log(f"Shots    : {shots}")

    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, "baseline_results.json")

    def _save(jobs: list):
        """Checkpoint-save current job list to disk."""
        payload = {
            'summary': {
                'total_circuits':      len(circuits),
                'successful_circuits': len(jobs),
                'backend':             backend_name,
                'provider':            provider_label,
            },
            'jobs': jobs,
        }
        with open(output_file, 'w') as f:
            json.dump(payload, f, indent=2)

    jobs = []

    # ==================================================================
    # Braket path  — synchronous, one circuit at a time
    # ==================================================================
    if is_braket:
        from qiskit import transpile
        from qiskit.transpiler import PassManager
        from qiskit.transpiler.passes import RemoveBarriers

        backend = _connect_braket(backend_name, profile=aws_profile, region=aws_region)

        for i, (circuit, name) in enumerate(zip(circuits, names)):
            log(f"\n[{i+1}/{len(circuits)}] {name}  ({circuit.num_qubits} qubits)")

            try:
                start = time.time()

                # Braket rejects 'barrier' instructions — remove them first.
                circ = PassManager([RemoveBarriers()]).run(circuit)

                # Transpile for routing / basis-gate mapping.
                # qiskit-braket-provider performs its own gate decomposition
                # internally (to_braket), so we only need Qiskit-level routing.
                transpiled = transpile(circ, backend=backend, optimization_level=1)
                log(f"  Transpiled: depth={transpiled.depth()}, gates={transpiled.size()}")

                # Submit task and block until result is available.
                log(f"  Submitting to {backend.name}...")
                task     = backend.run(transpiled, shots=shots)
                task_arn = task.job_id()
                log(f"  Task ARN: {task_arn}")

                log(f"  Waiting for result...")
                counts = task.result().get_counts()
                # qiskit-braket-provider may wrap single-experiment results in a list
                if isinstance(counts, list):
                    counts = counts[0]

                duration = time.time() - start
                log(f"  ✓ Done  ({duration:.1f}s, {len(counts)} unique outcomes)")

                jobs.append({
                    'job_id':          task_arn,
                    'circuit_ids':     [name],
                    'circuit_results': [counts],
                    'submit_time':     time.time(),
                    'duration':        duration,
                    'provider':        'braket',
                    'num_qubits':      circuit.num_qubits,
                })

            except Exception as e:
                log(f"  ✗ Error: {e}")
                import traceback
                traceback.print_exc()
                # Still record the failed circuit with its task ARN (if we have it)
                task_arn_saved = task_arn if 'task_arn' in dir() else f"failed_{name}"
                jobs.append({
                    'job_id':      task_arn_saved,
                    'circuit_ids': [name],
                    'submit_time': time.time(),
                    'provider':    'braket',
                    'num_qubits':  circuit.num_qubits,
                    'error':       str(e),
                })

            # Checkpoint after every circuit — Braket tasks are expensive
            # and the run may take hours; don't lose progress on a crash.
            _save(jobs)
            log(f"  Checkpoint saved ({i+1}/{len(circuits)} circuits complete)")

    # ==================================================================
    # IBM real device path  — async submission
    # ==================================================================
    elif use_real_device:
        from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler
        from qiskit import transpile

        log(f"\nConnecting to IBM Quantum...")
        service = QiskitRuntimeService(channel="ibm_quantum_platform", token=token)
        backend = service.backend(backend_name)
        sampler = Sampler(mode=backend)
        log(f"✓ Connected to {backend.name}")

        for i, (circuit, name) in enumerate(zip(circuits, names)):
            log(f"[{i+1}/{len(circuits)}] Submitting {name}  ({circuit.num_qubits} qubits)...")

            try:
                transpiled = transpile(circuit, backend=backend, optimization_level=1)
                job        = sampler.run([transpiled], shots=shots)
                job_id     = job.job_id()
                log(f"  → Job submitted: {job_id}")

                jobs.append({
                    'job_id':      job_id,
                    'circuit_ids': [name],
                    'submit_time': time.time(),
                    'num_qubits':  circuit.num_qubits,
                    'provider':    'ibm',
                })
                log(f"  - Tracking saved. Run --fetchresult to retrieve results later.")

            except Exception as e:
                log(f"  ✗ Error: {e}")
                import traceback
                traceback.print_exc()

        _save(jobs)

    # ==================================================================
    # IBM noise simulator path
    # ==================================================================
    else:
        simulator = QuantumSimulator(
            backend_name=backend_name,
            token=token,
            pkl_dir=output_dir,
            use_timestamp=False,
            device="GPU" if use_gpu else "CPU",
        )
        log(f"✓ Simulator initialized")

        for i, (circuit, name) in enumerate(zip(circuits, names)):
            log(f"[{i+1}/{len(circuits)}] Simulating {name}  ({circuit.num_qubits} qubits)...")

            try:
                start  = time.time()
                result = simulator.simulate(
                    circuit,
                    mode="offline",
                    shots=shots,
                    optimization_level=1,
                )
                duration = time.time() - start
                counts   = result.get_counts()
                log(f"  ✓ Done  ({duration:.1f}s, {len(counts)} unique outcomes)")

                jobs.append({
                    'job_id':          f"baseline_{name}",
                    'circuit_ids':     [name],
                    'circuit_results': [counts],
                    'submit_time':     time.time(),
                    'duration':        duration,
                    'provider':        'ibm',
                })

            except Exception as e:
                log(f"  ✗ Error: {e}")
                import traceback
                traceback.print_exc()

        _save(jobs)

    log(f"\n✓ Baseline results saved to {output_file}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Run baseline benchmark (no hypervisor). "
            "Supports IBM Quantum (noise simulator or real device) "
            "and AWS Braket (Ankaa-3, SV1, …)."
        )
    )
    parser.add_argument('--category', choices=['small', 'medium'], required=False,
                        help='Benchmark category (required unless --fetchresult)')
    parser.add_argument('--output-dir', required=True,
                        help='Output directory for results')
    parser.add_argument('--backend', default='ibm_kingston',
                        help='Backend name — IBM (ibm_kingston, …) or Braket (Ankaa-3, SV1, …)')
    parser.add_argument('--qasmbench-path', default='../QASMBench',
                        help='Path to QASMBench directory')
    parser.add_argument('--gpu', action='store_true',
                        help='Use GPU for IBM noise simulation (requires CUDA + qiskit-aer-gpu)')
    parser.add_argument('--shots', type=int, default=1024,
                        help='Number of measurement shots (default: 1024)')
    parser.add_argument('--repeat', type=int, default=1,
                        help='Repeat the workload N times (default: 1)')
    parser.add_argument('--realdevice', action='store_true',
                        help=(
                            'IBM only: submit to real hardware asynchronously; '
                            'use --fetchresult to collect results later. '
                            'For Braket backends this flag is ignored — '
                            'Braket always runs on the real device / managed simulator.'
                        ))
    parser.add_argument('--token', default=None,
                        help='IBM Quantum token (or set QISKIT_IBM_TOKEN env var)')
    parser.add_argument('--token-file', default=None,
                        help='Path to file containing IBM Quantum token')
    parser.add_argument('--fetchresult', action='store_true',
                        help=(
                            'Fetch results from previously submitted jobs. '
                            'For IBM: retrieves async SamplerV2 results. '
                            'For Braket: recovers results from an interrupted run.'
                        ))
    parser.add_argument('--test', type=int, default=None,
                        help='Test mode: only run first N circuits')
    # Braket-specific
    parser.add_argument('--profile', default=None,
                        help='AWS credential profile (Braket only, overrides AWS_PROFILE)')
    parser.add_argument('--region', default=None,
                        help='AWS region (Braket only, overrides AWS_DEFAULT_REGION)')

    args = parser.parse_args()

    use_braket = _is_braket_backend(args.backend)

    # ---- Resolve credentials ------------------------------------------------
    token = None
    if not use_braket:
        token = _resolve_ibm_token(args)

    # ---- --fetchresult -------------------------------------------------------
    if args.fetchresult:
        # IBM fetch requires a token; Braket fetch does not.
        if not use_braket and not token:
            print("Error: IBM Quantum token required for fetching IBM job results.")
            _token_error()

        log_file = os.path.join(
            args.output_dir,
            f'baseline_fetchresult_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'
        )
        logger = DualLogger(log_file)
        logger.info("Running in fetch result mode...")
        logger.info(f"Log file: {log_file}")

        fetch_baseline_results(
            output_dir=args.output_dir,
            token=token,
            aws_profile=args.profile,
            aws_region=args.region,
            logger=logger,
        )
        sys.exit(0)

    # ---- Validate credentials for IBM real device ---------------------------
    if not use_braket and args.realdevice and not token:
        print("Error: IBM Quantum token required for real device execution.")
        _token_error()

    # ---- --category required for normal runs --------------------------------
    if not args.category:
        print("Error: --category is required for running benchmarks.")
        print("  Use: --category small  or  --category medium")
        sys.exit(1)

    # ---- Load circuits -------------------------------------------------------
    loader, circuits, names = load_qasmbench_circuits(
        qasmbench_path=args.qasmbench_path,
        category=args.category,
    )
    print(f"✓ Loaded {len(circuits)} circuits")

    if args.test is not None and args.test > 0:
        original_count = len(circuits)
        circuits = circuits[:args.test]
        names    = names[:args.test]
        print(f"⚠ Test mode: limited to first {args.test} circuits (of {original_count})")

    if args.repeat > 1:
        print(f"\nRepeating workload {args.repeat} times and shuffling...")
        circuits = circuits * args.repeat
        names    = names    * args.repeat
        combined = list(zip(circuits, names))
        random.shuffle(combined)
        circuits, names = zip(*combined)
        circuits = list(circuits)
        names    = list(names)
        print(f"✓ Total circuits after repeat: {len(circuits)}")

    # ---- Logging ------------------------------------------------------------
    if use_braket:
        mode_str = "braket"
    elif args.realdevice:
        mode_str = "realdevice"
    else:
        mode_str = "simulator"

    log_file = os.path.join(
        args.output_dir,
        f'baseline_{mode_str}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'
    )
    logger = DualLogger(log_file)
    logger.info(f"Baseline Benchmark - {mode_str.upper()}")
    logger.info(f"Backend: {args.backend}")
    logger.info(f"Log file: {log_file}")
    logger.info(f"{'='*60}\n")

    # ---- Run -----------------------------------------------------------------
    run_baseline(
        backend_name=args.backend,
        circuits=circuits,
        names=names,
        output_dir=args.output_dir,
        shots=args.shots,
        use_gpu=args.gpu,
        token=token,
        use_real_device=args.realdevice,
        aws_profile=args.profile,
        aws_region=args.region,
        logger=logger,
    )
