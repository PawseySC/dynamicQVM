"""
DynQ benchmark runner for AWS Braket Rigetti Ankaa-3 (real device).

Runs QASMBench circuits one-at-a-time on Ankaa-3 using the DynQ allocator
for qubit-region selection and records results in the same JSON schema as the
existing IBM benchmark_results files, so all existing analysis scripts work
unchanged.

Output path:
    benchmark_results/rigetti_ankaa3/dynq/{category}/benchmark_results_<N>.json

Note: this standalone script runs one circuit per task for simplicity.
Use dynq_runner.py (--backend Ankaa-3) for the full DynQ combining strategy
where multiple circuits are packed into a single Braket task.

Schema alignment
----------------
The generated JSON matches benchmark_results/fez/dynq/small/benchmark_results_1.json
and benchmark_results/kingston/dynq/small_real/benchmark_results_1.json:

  jobs[*].job_id          = "{task_arn}_{program_id}"
  jobs[*].batch_id        = task_arn   (traceable Braket task ARN)
  jobs[*].circuit_ids     = [program_id]
  jobs[*].circuit_results = [counts_dict]  (bitstrings normalised to num_clbits)
  jobs[*].submit_time     = Unix timestamp
  jobs[*].duration        = seconds from submit to result retrieval

On failure a minimal 'error' field is added to the job entry; existing fields
are preserved so analysis scripts that don't look at 'error' are unaffected.

Usage:
    # Quick sanity check (1 circuit):
    python -m dynQ.benchmarks.run_dynq_braket_qasmbench \\
        --category small --limit 1 --shots 100

    # Full small suite:
    python -m dynQ.benchmarks.run_dynq_braket_qasmbench \\
        --category small --shots 1024

AWS credentials
---------------
Set AWS_PROFILE and AWS_DEFAULT_REGION before calling, or pass --profile /
--region on the command line.  For SSO accounts run:
    aws sso login --profile <profile>
"""

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# AWS credential defaults
# ---------------------------------------------------------------------------
# Leave AWS_PROFILE unset by default. Use --profile or the standard AWS
# credential chain when a named profile is needed.
os.environ.setdefault("AWS_DEFAULT_REGION", "us-east-1")

# ---------------------------------------------------------------------------
# Project path setup
# ---------------------------------------------------------------------------
_here = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.dirname(os.path.dirname(_here))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from qiskit import transpile
from qiskit_braket_provider import BraketProvider

from dynQ import DynQHypervisor
from dynQ.benchmarks.qasmbench_loader import load_qasmbench_circuits
from dynQ.compiler.circuit_combiner import MappingGenerator

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
_POLL_INTERVAL = 15        # seconds between status polls
_DEFAULT_SHOTS = 1024
_DEFAULT_BACKEND = "Ankaa-3"
_DEFAULT_OPT_LEVEL = 1


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def counts_normalize(counts: Dict[str, int], num_clbits: int) -> Dict[str, int]:
    """
    Normalise a raw counts dict for consistency with the existing analysis pipeline.

    Derived from dynQ/benchmarks/analyze_fidelity.py::normalize_counts() (line 48-62):
      - That function calls  k.replace(' ', '')  but does NOT reverse bits.
      - reverse_bitstrings() is only called when --reverse-bits is passed explicitly.
      - IBM and Braket (via qiskit-braket-provider) both use the Qiskit convention
        where qubit-0 maps to the rightmost bit; no reversal is required here.

    We additionally zero-pad keys to num_clbits so they match the ideal-result
    keys used in benchmark_results/ideal_results.json.

    Args:
        counts:     Raw dict from job.result().get_counts().
        num_clbits: Expected key length (circuit.num_clbits).

    Returns:
        Normalised counts dict with keys of length num_clbits, no spaces.
    """
    normalised: Dict[str, int] = {}
    for k, v in counts.items():
        clean = k.replace(' ', '')
        if len(clean) < num_clbits:
            clean = clean.zfill(num_clbits)
        normalised[clean] = normalised.get(clean, 0) + int(v)
    return normalised


def _next_result_index(output_dir: str) -> int:
    """Return the smallest N such that benchmark_results_N.json does not exist."""
    n = 1
    while os.path.exists(os.path.join(output_dir, f"benchmark_results_{n}.json")):
        n += 1
    return n


def _poll_until_done(job, task_arn: str, log, poll_interval: int) -> bool:
    """
    Block until the Braket task reaches a terminal state.

    Returns True if DONE, False if FAILED/CANCELLED/ERROR or unknown state
    after an exception.
    """
    t0 = time.time()
    while True:
        try:
            status = job.status()
            name = status.name if hasattr(status, 'name') else str(status)
        except Exception as exc:
            log.warning(f"    status() raised: {exc}")
            name = "UNKNOWN"

        elapsed = time.time() - t0
        log.info(f"    [{elapsed:6.1f}s] status={name}")

        if name == "DONE":
            return True
        if name in ("FAILED", "CANCELLED", "CANCELLING", "ERROR"):
            log.error(f"    Task {task_arn} ended with terminal status: {name}")
            return False

        time.sleep(poll_interval)


class _DualLogger:
    """Log to both stdout and a file (re-uses DualLogger pattern from dynq_runner)."""

    def __init__(self, log_file: str):
        os.makedirs(os.path.dirname(log_file) if os.path.dirname(log_file) else '.', exist_ok=True)
        logger = logging.getLogger(f"braket_benchmark_{id(self)}")
        logger.setLevel(logging.DEBUG)
        logger.handlers.clear()
        logger.propagate = False

        fh = logging.FileHandler(log_file, mode='a')
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        logger.addHandler(fh)

        ch = logging.StreamHandler(sys.stdout)
        ch.setLevel(logging.INFO)
        ch.setFormatter(logging.Formatter('%(message)s'))
        logger.addHandler(ch)

        self._logger = logger

    def info(self, msg: str):    self._logger.info(msg)
    def warning(self, msg: str): self._logger.warning(msg)
    def error(self, msg: str):   self._logger.error(msg)
    def debug(self, msg: str):   self._logger.debug(msg)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="DynQ benchmark on AWS Braket Rigetti Ankaa-3 (real device)"
    )
    parser.add_argument("--backend-name", default=_DEFAULT_BACKEND,
                        help="Braket backend name (default: Ankaa-3)")
    parser.add_argument("--category", choices=["small", "medium", "large"], default="small",
                        help="QASMBench category (default: small)")
    parser.add_argument("--shots", type=int, default=_DEFAULT_SHOTS,
                        help=f"Measurement shots (default: {_DEFAULT_SHOTS})")
    parser.add_argument("--start", type=int, default=0,
                        help="Index of first circuit to run (default: 0)")
    parser.add_argument("--limit", type=int, default=-1,
                        help="Max circuits to run; -1 = all (default: -1)")
    parser.add_argument("--optimization-level", type=int, default=_DEFAULT_OPT_LEVEL,
                        help=f"Qiskit transpile optimisation level 0-3 (default: {_DEFAULT_OPT_LEVEL})")
    parser.add_argument("--seed-transpiler", type=int, default=None,
                        help="Seed for transpiler RNG (optional, for reproducibility)")
    parser.add_argument("--qasmbench-path", default="../QASMBench",
                        help="Path to QASMBench directory (default: ../QASMBench)")
    parser.add_argument("--output-base", default="benchmark_results/rigetti_ankaa3/dynq",
                        help="Base output directory (default: benchmark_results/rigetti_ankaa3/dynq)")
    parser.add_argument("--poll-interval", type=int, default=_POLL_INTERVAL,
                        help=f"Seconds between task status polls (default: {_POLL_INTERVAL})")
    parser.add_argument("--region", default=None,
                        help="AWS region (overrides AWS_DEFAULT_REGION env var)")
    parser.add_argument("--profile", default=None,
                        help="AWS SSO/credential profile (overrides AWS_PROFILE env var)")
    args = parser.parse_args()

    # Override AWS env vars if CLI args provided
    if args.region:
        os.environ["AWS_DEFAULT_REGION"] = args.region
    if args.profile:
        os.environ["AWS_PROFILE"] = args.profile

    # ---- Output directory and workload ID ---------------------------------
    output_dir = os.path.join(args.output_base, args.category)
    os.makedirs(output_dir, exist_ok=True)
    workload_id = _next_result_index(output_dir)
    results_file = os.path.join(output_dir, f"benchmark_results_{workload_id}.json")

    # ---- Logging ----------------------------------------------------------
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(output_dir, f"braket_dynq_{args.category}_{workload_id}_{ts}.log")
    log = _DualLogger(log_file)

    log.info("=" * 70)
    log.info(f"DynQ Braket Benchmark — Workload {workload_id}")
    log.info(f"Backend : {args.backend_name}")
    log.info(f"Category: {args.category}  shots={args.shots}  opt={args.optimization_level}")
    log.info(f"Output  : {results_file}")
    log.info(f"Log     : {log_file}")
    log.info("=" * 70)

    # ---- Connect to Braket ------------------------------------------------
    log.info("\nConnecting to AWS Braket …")
    try:
        provider = BraketProvider()
        backend = provider.get_backend(args.backend_name)
        log.info(f"✓ Backend: {backend.name}  qubits={backend.num_qubits}")
    except Exception as exc:
        log.error(f"✗ Could not connect to Braket backend '{args.backend_name}': {exc}")
        log.error("  Check AWS credentials (aws sso login) and region.")
        sys.exit(1)

    # ---- Load circuits ----------------------------------------------------
    log.info(f"\nLoading QASMBench '{args.category}' circuits from: {args.qasmbench_path}")
    try:
        _, all_circuits, all_names = load_qasmbench_circuits(
            qasmbench_path=args.qasmbench_path,
            category=args.category
        )
    except Exception as exc:
        log.error(f"✗ Failed to load circuits: {exc}")
        sys.exit(1)

    # Slice by start / limit
    circuits = all_circuits[args.start:]
    names = all_names[args.start:]
    if args.limit > 0:
        circuits = circuits[:args.limit]
        names = names[:args.limit]

    log.info(f"✓ {len(circuits)} circuits selected "
             f"(start={args.start}, limit={args.limit}, total_available={len(all_circuits)})")

    if not circuits:
        log.error("No circuits to run. Check --start / --limit and QASMBench path.")
        sys.exit(1)

    # ---- Initialise DynQ hypervisor (for allocation only) ----------------
    log.info("\nInitialising DynQ hypervisor (discovering atomic units) …")
    discovery_start = time.time()
    try:
        hypervisor = DynQHypervisor(
            backend,
            auto_discover=True,
            discovery_params={
                'method': 'louvain',
                'resolution': 1.0,
                'min_size': 3,
                'max_size': 20,
            }
        )
    except Exception as exc:
        log.error(f"✗ Hypervisor initialisation failed: {exc}")
        log.error("  The Braket backend may not expose the coupling map needed by DynQ.")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    discovery_time = time.time() - discovery_start
    log.info(f"✓ Discovered {len(hypervisor.atomic_units)} atomic units in {discovery_time:.2f}s")
    log.info(f"  Unit sizes: {[u.size for u in hypervisor.atomic_units]}")

    # Save atomic units file (mirrors dynq_runner.py behaviour)
    atomic_units_file = os.path.join(output_dir, f"atomic_units_{workload_id}.json")
    hypervisor.save_atomic_units(atomic_units_file)
    log.info(f"✓ Atomic units saved: {atomic_units_file}")

    # ---- Initialise results data structure --------------------------------
    # Schema mirrors benchmark_results/fez/dynq/small/benchmark_results_1.json
    # and benchmark_results/kingston/dynq/small_real/benchmark_results_1.json
    results_data: Dict[str, Any] = {
        "summary": {
            "total_circuits": len(circuits),
            "allocated_circuits": 0,
            "failed_allocations": 0,
            "allocation_success_rate": 0.0,
            "total_jobs": 0,
            "total_time_seconds": 0.0,
            "atomic_units": {
                "total_units": len(hypervisor.atomic_units),
                "discovery_time": discovery_time,
                "unit_sizes": [u.size for u in hypervisor.atomic_units],
                "unit_scores": [u.score for u in hypervisor.atomic_units],
            },
        },
        "allocations": [],
        "jobs": [],
        "start_time": time.time(),
        "end_time": None,
    }

    def _checkpoint():
        """Flush current state to disk after each circuit."""
        snap = dict(results_data)
        snap["end_time"] = time.time()
        snap["summary"] = dict(results_data["summary"])
        snap["summary"]["total_time_seconds"] = snap["end_time"] - results_data["start_time"]
        n_alloc = snap["summary"]["allocated_circuits"]
        n_total = snap["summary"]["total_circuits"]
        snap["summary"]["allocation_success_rate"] = n_alloc / n_total if n_total else 0.0
        with open(results_file, 'w') as fh:
            json.dump(snap, fh, indent=2)

    # ---- Process circuits one-at-a-time -----------------------------------
    log.info(f"\n{'='*70}")
    log.info("Running circuits on Braket (no combining – one task per circuit)")
    log.info(f"{'='*70}")

    for idx, (circuit, name) in enumerate(zip(circuits, names)):
        circuit_global_idx = args.start + idx
        program_id = f"{name}_{circuit_global_idx}"

        log.info(f"\n[{idx+1}/{len(circuits)}] {name}  "
                 f"(qubits={circuit.num_qubits}, clbits={circuit.num_clbits}, "
                 f"program_id={program_id})")

        # -- Allocation --
        hypervisor.deallocate_all()
        try:
            allocations = hypervisor.allocate_batch([circuit], program_ids=[program_id])
        except Exception as exc:
            log.error(f"  ✗ allocate_batch raised: {exc}")
            allocations = []

        if not allocations:
            log.warning(f"  ✗ Allocation failed — circuit too large for any atomic unit")
            results_data["summary"]["failed_allocations"] += 1
            job_entry: Dict[str, Any] = {
                "job_id": f"alloc_failed_{program_id}",
                "circuit_ids": [program_id],
                "circuit_results": [{}],
                "submit_time": time.time(),
                "duration": 0,
                "batch_id": "alloc_failed",
                "error": "Allocation failed: no atomic unit large enough",
            }
            results_data["jobs"].append(job_entry)
            _checkpoint()
            continue

        allocation = allocations[0]
        results_data["allocations"].append(allocation.to_dict())
        results_data["summary"]["allocated_circuits"] += 1
        log.info(f"  ✓ Allocated to qubits {allocation.physical_qubits[:6]}"
                 f"{'…' if len(allocation.physical_qubits) > 6 else ''} "
                 f"(unit={allocation.atomic_units_used})")

        # -- Transpile --
        transpile_kwargs: Dict[str, Any] = {
            "backend": backend,
            "optimization_level": args.optimization_level,
        }
        if args.seed_transpiler is not None:
            transpile_kwargs["seed_transpiler"] = args.seed_transpiler

        # Use the allocation's physical qubits as the initial layout so
        # Qiskit respects DynQ's topology-aware placement decision.
        try:
            initial_layout = MappingGenerator.create_initial_layout(circuit, allocation)
            transpile_kwargs["initial_layout"] = initial_layout
        except Exception as exc:
            log.warning(f"  ⚠ Could not build initial_layout: {exc} — transpiling without it")

        submit_time = time.time()
        try:
            transpiled = transpile(circuit, **transpile_kwargs)
            log.info(f"  ✓ Transpiled: depth={transpiled.depth()}, gates={transpiled.size()}")
        except Exception as exc:
            log.error(f"  ✗ Transpile failed: {exc}")
            job_entry = {
                "job_id": f"transpile_failed_{program_id}",
                "circuit_ids": [program_id],
                "circuit_results": [{}],
                "submit_time": submit_time,
                "duration": 0,
                "batch_id": "transpile_failed",
                "error": f"Transpile failed: {exc}",
            }
            results_data["jobs"].append(job_entry)
            results_data["summary"]["total_jobs"] += 1
            _checkpoint()
            continue

        # -- Submit to Braket --
        try:
            task = backend.run(transpiled, shots=args.shots)
            task_arn = task.job_id()
            log.info(f"  → Submitted. Task ARN: {task_arn}")
        except Exception as exc:
            log.error(f"  ✗ backend.run() failed: {exc}")
            job_entry = {
                "job_id": f"submit_failed_{program_id}",
                "circuit_ids": [program_id],
                "circuit_results": [{}],
                "submit_time": submit_time,
                "duration": time.time() - submit_time,
                "batch_id": "submit_failed",
                "error": f"backend.run() failed: {exc}",
            }
            results_data["jobs"].append(job_entry)
            results_data["summary"]["total_jobs"] += 1
            _checkpoint()
            continue

        # -- Poll until done --
        log.info(f"  → Polling every {args.poll_interval}s …")
        try:
            success = _poll_until_done(task, task_arn, log, args.poll_interval)
        except Exception as exc:
            log.error(f"  ✗ Polling raised: {exc}")
            success = False

        duration = time.time() - submit_time

        if not success:
            job_entry = {
                "job_id": task_arn,
                "circuit_ids": [program_id],
                "circuit_results": [{}],
                "submit_time": submit_time,
                "duration": duration,
                "batch_id": task_arn,
                "error": "Task did not complete successfully",
            }
            results_data["jobs"].append(job_entry)
            results_data["summary"]["total_jobs"] += 1
            _checkpoint()
            continue

        # -- Retrieve results --
        try:
            # retrieve_job re-fetches the job object by ARN (matches example usage)
            retrieved = backend.retrieve_job(task_arn)
            raw_result = retrieved.result()
            raw_counts = raw_result.get_counts()
            if isinstance(raw_counts, list):
                raw_counts = raw_counts[0]
            counts = counts_normalize(raw_counts, circuit.num_clbits)

            total_shots = sum(counts.values())
            log.info(f"  ✓ {total_shots} shots, {len(counts)} unique bitstrings")
            log.info(f"    top-3: {dict(list(sorted(counts.items(), key=lambda x:-x[1])[:3]))}")

            # job_id format mirrors kingston real-device results:
            # "{batch_id}_{circuit_id}" where batch_id = underlying job/task id
            job_entry = {
                "job_id": f"{task_arn}_{program_id}",
                "circuit_ids": [program_id],
                "circuit_results": [counts],
                "submit_time": submit_time,
                "duration": duration,
                "batch_id": task_arn,
            }
            results_data["jobs"].append(job_entry)
            results_data["summary"]["total_jobs"] += 1

        except Exception as exc:
            log.error(f"  ✗ Result retrieval failed: {exc}")
            import traceback
            traceback.print_exc()
            job_entry = {
                "job_id": task_arn,
                "circuit_ids": [program_id],
                "circuit_results": [{}],
                "submit_time": submit_time,
                "duration": duration,
                "batch_id": task_arn,
                "error": f"Result retrieval failed: {exc}",
            }
            results_data["jobs"].append(job_entry)
            results_data["summary"]["total_jobs"] += 1

        # Checkpoint after every circuit (crash-safe)
        _checkpoint()
        log.info(f"  ✓ Checkpoint written to {results_file}")

    # ---- Final save -------------------------------------------------------
    results_data["end_time"] = time.time()
    total_time = results_data["end_time"] - results_data["start_time"]
    n_alloc = results_data["summary"]["allocated_circuits"]
    n_total = results_data["summary"]["total_circuits"]

    results_data["summary"]["total_time_seconds"] = total_time
    results_data["summary"]["allocation_success_rate"] = n_alloc / n_total if n_total else 0.0

    with open(results_file, 'w') as fh:
        json.dump(results_data, fh, indent=2)

    log.info(f"\n{'='*70}")
    log.info("Benchmark complete")
    log.info(f"{'='*70}")
    log.info(f"Total circuits  : {n_total}")
    log.info(f"Allocated       : {n_alloc} ({n_alloc/n_total:.1%})" if n_total else "Allocated: 0")
    log.info(f"Failed alloc    : {results_data['summary']['failed_allocations']}")
    log.info(f"Total jobs      : {results_data['summary']['total_jobs']}")
    log.info(f"Total time      : {total_time:.1f}s")
    log.info(f"Results file    : {results_file}")

    return 0


# ---------------------------------------------------------------------------
# Minimal sanity check (Bell circuit on Ankaa-3)
# ---------------------------------------------------------------------------

def run_bell_sanity_check(
    backend_name: str = "Ankaa-3",
    shots: int = 100,
    profile: str = None,
    region: str = None,
):
    """
    Submit a 2-qubit Bell circuit to a Braket backend and print counts.

    Use this to verify that backend.run() → get_counts() works end-to-end
    before running the full benchmark.

    Args:
        backend_name: Braket backend name (default: Ankaa-3)
        shots:        Number of measurement shots (default: 100)
        profile:      AWS SSO/credential profile (overrides AWS_PROFILE)
        region:       AWS region (overrides AWS_DEFAULT_REGION)

    Example:
        from dynQ.benchmarks.run_dynq_braket_qasmbench import run_bell_sanity_check
        run_bell_sanity_check(backend_name="Ankaa-3", shots=100,
                              profile="your-aws-profile", region="us-west-1")
    """
    if region:
        os.environ["AWS_DEFAULT_REGION"] = region
    if profile:
        os.environ["AWS_PROFILE"] = profile

    from qiskit import QuantumCircuit
    print(f"\n=== Bell circuit sanity check on {backend_name} ===")

    provider = BraketProvider()
    backend = provider.get_backend(backend_name)
    print(f"Backend: {backend.name}, qubits={backend.num_qubits}")

    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    print("Circuit:")
    print(qc.draw("text"))

    transpiled = transpile(qc, backend=backend, optimization_level=1)
    print(f"Transpiled: depth={transpiled.depth()}, gates={transpiled.size()}")

    task = backend.run(transpiled, shots=shots)
    task_arn = task.job_id()
    print(f"Task ARN: {task_arn}")

    print("Polling …", end='', flush=True)
    while True:
        status = task.status()
        name = status.name if hasattr(status, 'name') else str(status)
        print(f" {name}", end='', flush=True)
        if name == "DONE":
            break
        if name in ("FAILED", "CANCELLED", "ERROR"):
            print(f"\nTask failed with status: {name}")
            return
        time.sleep(10)

    retrieved = backend.retrieve_job(task_arn)
    raw = retrieved.result().get_counts()
    if isinstance(raw, list):
        raw = raw[0]
    counts = counts_normalize(raw, 2)
    print(f"\nCounts (normalised): {counts}")
    total = sum(counts.values())
    print(f"Total shots: {total}")
    print("=== Sanity check passed ===\n")


if __name__ == "__main__":
    sys.exit(main())
