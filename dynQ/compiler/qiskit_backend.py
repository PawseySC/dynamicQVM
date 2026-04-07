"""
Qiskit backend integration for circuit execution.

Supports two execution paths, selected automatically at construction time:

  1. IBM Runtime SamplerV2 path  (self._use_sampler = True)
     - Activated when qiskit_ibm_runtime is installed AND the backend is an
       instance of qiskit_ibm_runtime.IBMBackend.
     - Combines multiple circuits into a single job for throughput.
     - Demultiplexes results via DynQJob / CircuitCombiner.

  2. backend.run() path  (self._use_sampler = False)
     - Activated for any other Qiskit-compatible backend (e.g. AWS Braket via
       qiskit-braket-provider, Aer without IBM Runtime, etc.).
     - Circuits are ALSO combined into a single task using CircuitCombiner,
       then submitted via backend.run().
     - Results are demultiplexed from the flat get_counts() dict inside
       BackendRunBatchJob.result() using CircuitCombiner.demultiplex_results().

Path selection uses isinstance(backend, IBMBackend) — not a duck-type probe —
because IBM's SamplerV2 accepts any BackendV2 without raising an error.
"""

from typing import Dict, List, Union

from qiskit import ClassicalRegister, QuantumCircuit, transpile
from qiskit.providers import JobV1
from qiskit.transpiler import CouplingMap, PassManager
from qiskit.transpiler.passes import RemoveBarriers

# IBM Runtime is optional – only IBM Quantum backends need it.
# We import at module level so the try/except runs once.
try:
    from qiskit_ibm_runtime import SamplerV2 as _IBMSamplerV2
    from qiskit_ibm_runtime import IBMBackend as _IBMBackend
    _HAS_IBM_RUNTIME = True
except ImportError:
    _HAS_IBM_RUNTIME = False
    _IBMSamplerV2 = None   # type: ignore[assignment,misc]
    _IBMBackend = None     # type: ignore[assignment,misc]

from ..api.qvm_request import AllocationResult
from .circuit_combiner import CircuitCombiner


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _effective_num_qubits(backend) -> int:
    """Return the number of Qiskit qubit indices the backend can accept.

    qiskit-braket-provider remaps Qiskit qubit indices to *physical* device
    labels via ``backend.qubit_labels``.  AWS Braket validates circuit width
    as ``max(physical_label) + 1 <= device_qubit_count``.

    When the device topology has non-contiguous labels (e.g. Rigetti Ankaa-3
    skips physical positions 42 and 48, so labels run 0-41, 43-47, 49-83
    for 82 active qubits) the highest labels (82, 83) cause
    ``max_label + 1 = 84 > 82`` and a ``ValidationException``.

    This helper reduces the usable index count so that every index maps to a
    physical label whose ``label + 1 <= device_qubit_count``.  For non-Braket
    backends the probes are harmless no-ops.
    """
    n = backend.num_qubits

    # Probe 1: Braket paradigm.qubitCount (topology vs active mismatch)
    try:
        qc = backend._device.properties.paradigm.qubitCount
        if isinstance(qc, int) and 0 < qc < n:
            n = qc
    except Exception:
        pass

    # Probe 2: qubit_labels gap — indices whose physical label >= device_limit
    # would make max_label + 1 > device_limit, triggering Braket validation.
    # Trim from the end until the last used label fits.
    try:
        labels = backend.qubit_labels
        if labels is not None and len(labels) >= n:
            device_limit = n  # fixed comparison target
            while n > 0 and labels[n - 1] >= device_limit:
                n -= 1
    except Exception:
        pass

    return n


def _extract_counts(result) -> Dict[str, int]:
    """
    Extract a counts dict from a Qiskit job result object.

    Handles two formats encountered across providers:
      - result.get_counts()  → dict[str, int]   (standard / Braket)
      - result.get_counts()  → list[dict]        (some providers wrap in a list)
    """
    raw = result.get_counts()
    if isinstance(raw, list):
        raw = raw[0]
    return raw


def _normalise_counts(counts: Dict[str, int], num_clbits: int) -> Dict[str, int]:
    """
    Normalise a raw counts dict for consistency with the existing pipeline.

    Rules (derived from dynQ/benchmarks/analyze_fidelity.py::normalize_counts()):
      - Strip spaces: analyze_fidelity does  k.replace(' ', '')
      - Zero-pad keys to num_clbits length so they match ideal-result keys
      - Do NOT reverse bitstrings: analyze_fidelity does not reverse by default;
        IBM and Braket (qiskit-braket-provider) both use the Qiskit convention
        where qubit-0 is the rightmost bit.

    Args:
        counts:     Raw counts dict from get_counts().
        num_clbits: Expected key length (circuit.num_clbits).

    Returns:
        Normalised counts dict with consistent bitstring keys.
    """
    normalised: Dict[str, int] = {}
    for k, v in counts.items():
        clean = k.replace(' ', '')
        if len(clean) < num_clbits:
            clean = clean.zfill(num_clbits)
        normalised[clean] = normalised.get(clean, 0) + int(v)
    return normalised


# ---------------------------------------------------------------------------
# Job wrappers
# ---------------------------------------------------------------------------

class DynQJob(JobV1):
    """Wrapper for IBM Runtime jobs with result demultiplexing."""

    def __init__(self, job: JobV1, clbit_counts: List[int], backend):
        self._job = job
        self.clbit_counts = clbit_counts
        self._backend = backend
        super().__init__(backend, job.job_id())

    def result(self) -> List[Dict[str, int]]:
        """
        Get demultiplexed results for individual circuits.

        Returns:
            List of measurement count dictionaries, one per circuit
        """
        result = self._job.result()

        try:
            if hasattr(result[0], 'data'):
                counts = result[0].data.meas.get_counts()
            else:
                counts = result.get_counts()
        except (AttributeError, IndexError):
            try:
                counts = result[0].join_data().get_counts()
            except Exception:
                counts = list(result[0].data.values())[0].get_counts()

        combiner = CircuitCombiner(self._backend.num_qubits)
        return combiner.demultiplex_results(counts, self.clbit_counts)

    def job_id(self):
        return self._job.job_id()

    def status(self):
        return self._job.status()

    def submit(self):
        if hasattr(self._job, 'submit'):
            self._job.submit()

    def time_taken(self) -> float:
        try:
            metadata = self._job.result().metadata
            if 'execution' in metadata and 'execution_spans' in metadata['execution']:
                return metadata['execution']['execution_spans'].duration
        except Exception:
            pass
        try:
            return self._job.result().time_taken
        except Exception:
            return 0.0


class BackendRunBatchJob:
    """
    Wrapper for a single backend.run() job covering a combined circuit.

    Used when QiskitBackendRunner cannot initialise IBM SamplerV2, e.g. when
    the backend is an AWS Braket QPU/simulator accessed via
    qiskit-braket-provider.

    How combining works on this path
    ---------------------------------
    CircuitCombiner.combine_circuits() places all sub-circuits on
    non-overlapping qubit regions and appends their classical registers in
    order.  The combined circuit is submitted as one backend.run() call.

    get_counts() returns a dict whose keys are space-separated register
    sub-strings (Qiskit convention) e.g. "b2 b1 b0" for three registers.
    CircuitCombiner.demultiplex_results() strips spaces and slices from right
    to left by clbit_counts, recovering one counts dict per sub-circuit.
    """

    def __init__(self, job, clbit_counts: List[int], backend):
        """
        Args:
            job:          Provider job for the combined circuit.
            clbit_counts: Number of classical bits per sub-circuit.
            backend:      Backend reference (for CircuitCombiner).
        """
        self._job = job
        self.clbit_counts = clbit_counts
        self._backend = backend

    # ------------------------------------------------------------------
    # Public interface (mirrors DynQJob / JobV1 where practical)
    # ------------------------------------------------------------------

    def job_id(self) -> str:
        return self._job.job_id()

    def status(self):
        return self._job.status()

    def result(self) -> List[Dict[str, int]]:
        """
        Retrieve, demultiplex, and normalise results (blocking).

        Returns:
            List of normalised counts dicts, one per sub-circuit.
        """
        raw_result = self._job.result()
        combined_counts = _extract_counts(raw_result)
        combiner = CircuitCombiner(self._backend.num_qubits)
        individual = combiner.demultiplex_results(combined_counts, self.clbit_counts)
        return [
            _normalise_counts(counts, n)
            for counts, n in zip(individual, self.clbit_counts)
        ]

    def submit(self):
        """No-op: job is submitted at construction time via backend.run()."""
        pass

    def time_taken(self) -> float:
        """Not tracked; returns 0."""
        return 0.0


# ---------------------------------------------------------------------------
# Main runner class
# ---------------------------------------------------------------------------

class QiskitBackendRunner:
    """
    Handles circuit execution on Qiskit backends.

    Both IBM and non-IBM paths use CircuitCombiner to combine all circuits into
    a single physical circuit before submission.  Results are demultiplexed
    automatically.  The execution path is chosen in __init__ via feature
    detection (no provider name checks).
    """

    def __init__(self, backend):
        """
        Initialize backend runner with automatic execution-path detection.

        Tries to create IBM SamplerV2(mode=backend).  If that succeeds the IBM
        path is used.  If it raises any exception the backend.run() path is
        used instead (Braket and other non-IBM backends).

        Args:
            backend: Any Qiskit-compatible backend.
        """
        self.backend = backend

        # ---- Execution path detection ------------------------------------
        # Use IBM SamplerV2 only for genuine IBM Quantum backends.
        # SamplerV2 silently accepts any BackendV2 (including Braket), so a
        # duck-type try/except is not sufficient — we check isinstance first.
        self.sampler = None
        self._use_sampler = False

        if _HAS_IBM_RUNTIME and isinstance(backend, _IBMBackend):
            try:
                self.sampler = _IBMSamplerV2(mode=backend)
                self._use_sampler = True
            except Exception:
                pass
        # -----------------------------------------------------------------

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def run_combined(
        self,
        circuits: List[QuantumCircuit],
        allocations: List[AllocationResult],
        shots: int = 1024,
        optimization_level: int = 1,
        **kwargs
    ) -> Union[DynQJob, BackendRunBatchJob]:
        """
        Run circuits on the backend using DynQ's circuit-combining strategy.

        All circuits are combined into a single physical circuit via
        CircuitCombiner before submission.  Results are demultiplexed by
        slicing the combined bitstring by per-circuit clbit counts.

        IBM SamplerV2 path
        ------------------
        Submits combined circuit via SamplerV2.  Returns DynQJob.

        backend.run() path  (Braket and other non-IBM backends)
        --------------------------------------------------------
        Submits combined circuit via backend.run().  Returns BackendRunBatchJob
        whose result() calls get_counts() and demultiplexes via
        CircuitCombiner.demultiplex_results().

        Args:
            circuits:           List of circuits to execute.
            allocations:        Matching list of allocation results.
            shots:              Number of measurement shots.
            optimization_level: Qiskit optimization level (0-3).
            **kwargs:           Forwarded to sampler.run() / backend.run().

        Returns:
            DynQJob (IBM path) or BackendRunBatchJob (backend.run() path).
        """
        if len(circuits) != len(allocations):
            raise ValueError("Number of circuits must match number of allocations")

        # Combine circuits (common to both paths)
        n = _effective_num_qubits(self.backend)
        combiner = CircuitCombiner(n)
        combined_circuit, clbit_counts = combiner.combine_circuits(circuits, allocations)

        if self._use_sampler:
            # ---- IBM SamplerV2 path --------------------------------------
            combined_circuit = transpile(
                combined_circuit,
                backend=self.backend,
                optimization_level=optimization_level
            )
            job = self.sampler.run([combined_circuit], shots=shots, **kwargs)
            return DynQJob(job, clbit_counts, self.backend)
        else:
            # ---- backend.run() path (Braket, Aer without IBM Runtime) ----
            #
            # Gate decomposition is handled by qiskit-braket-provider's
            # to_braket() — we must NOT decompose here to avoid double-
            # transpilation that corrupts circuits.
            #
            # Routing (SWAP insertion) is only needed for QPUs with a real
            # coupling map.  For fully-connected simulators (SV1, DM1, TN1)
            # coupling_map is None and we skip transpilation entirely so
            # the provider's own transpile does not reassign our layout.
            if self.backend.coupling_map is not None:
                raw_edges = self.backend.coupling_map.get_edges()
                restricted_coupling = CouplingMap(
                    [list(e) for e in raw_edges if e[0] < n and e[1] < n]
                )
                combined_circuit = transpile(
                    combined_circuit,
                    coupling_map=restricted_coupling,
                    initial_layout=list(range(n)),
                    optimization_level=optimization_level,
                )

            # Braket (SV1, QPUs) rejects 'barrier' instructions; strip them.
            # Barriers are optimiser hints only — removing them is always safe.
            combined_circuit = PassManager([RemoveBarriers()]).run(combined_circuit)

            # Braket managed simulators (SV1, DM1, TN1) require ALL qubits in
            # the circuit register to have operations AND measurements.
            # Identify idle qubits (no instructions after barrier removal).
            used_qubits = {
                combined_circuit.find_bit(qubit).index
                for inst, qargs, _ in combined_circuit.data
                for qubit in qargs
            }
            idle_qubits = [
                q for q in range(combined_circuit.num_qubits)
                if q not in used_qubits
            ]
            if idle_qubits:
                # Measure idle qubits into a dummy classical register.
                # Adding the register LAST places its bits at the LEFT of the
                # combined bitstring (Qiskit convention: first register added
                # → rightmost bits).  demultiplex_results() slices from the
                # right using clbit_counts, so the leftmost dummy bits are
                # automatically ignored during demultiplexing.
                dummy_creg = ClassicalRegister(len(idle_qubits), 'creg_idle')
                combined_circuit.add_register(dummy_creg)
                for idx, q in enumerate(idle_qubits):
                    combined_circuit.id(q)
                    combined_circuit.measure(q, dummy_creg[idx])

            job = self.backend.run(combined_circuit, shots=shots, **kwargs)
            return BackendRunBatchJob(job, clbit_counts, self.backend)

    def run_single(
        self,
        circuit: QuantumCircuit,
        allocation: AllocationResult,
        shots: int = 1024,
        optimization_level: int = 1,
        **kwargs
    ) -> Dict[str, int]:
        """
        Run a single circuit on the backend.

        Args:
            circuit: Circuit to execute
            allocation: Allocation result
            shots: Number of measurement shots
            optimization_level: Qiskit optimization level
            **kwargs: Additional arguments

        Returns:
            Measurement counts dictionary
        """
        job = self.run_combined([circuit], [allocation], shots, optimization_level, **kwargs)
        return job.result()[0]
