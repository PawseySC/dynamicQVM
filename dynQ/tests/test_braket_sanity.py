"""
Braket integration tests — three layers of coverage.

Layer 1 — BraketLocalBackend (default, no AWS needed)
-------------------------------------------------------
  pytest dynQ/tests/test_braket_sanity.py -v

  Runs BraketLocalBackend on the local machine.
  No AWS credentials required.  CI-safe.  Free.

Layer 2 — Managed Braket simulator (AWS SV1)
---------------------------------------------
  pytest dynQ/tests/test_braket_sanity.py -v --braket-backend sv1 \\
      --aws-profile your-aws-profile --aws-region us-east-1

  Requires valid AWS credentials.  Small cost per task.

Layer 3 — Real QPU (Ankaa-3)
------------------------------
  pytest dynQ/tests/test_braket_sanity.py -v --braket-backend ankaa-3 \\
      --aws-profile your-aws-profile --aws-region us-west-1

  Requires valid AWS credentials.  Incurs QPU charges.

All tests are automatically skipped if qiskit-braket-provider is not installed.
"""

import pytest

try:
    from qiskit_braket_provider import BraketLocalBackend, BraketProvider
    _HAS_BRAKET = True
except ImportError:
    _HAS_BRAKET = False

pytestmark = pytest.mark.skipif(
    not _HAS_BRAKET,
    reason="qiskit-braket-provider not installed; run pip install -e ./qiskit-braket-provider"
)

# Minimum fraction of shots that must be in the ideal Bell outcomes {'00','11'}
# when running on a real QPU.  Simulators are held to exact (100%) fidelity.
_QPU_BELL_FIDELITY_THRESHOLD = 0.70

_SIMULATOR_BACKENDS = {"local", "SV1", "DM1", "TN1"}


def _assert_bell_counts(counts: dict, shots: int, backend_name: str) -> None:
    """Assert Bell-state correctness with tolerance for real-QPU noise."""
    total = sum(counts.values())
    assert total == shots, f"Expected {shots} shots, got {total}"

    assert '00' in counts and '11' in counts, (
        f"Bell state missing dominant outcomes. Got: {counts}"
    )

    if backend_name in _SIMULATOR_BACKENDS:
        # Simulators are noiseless — only '00' and '11' should appear.
        unexpected = set(counts.keys()) - {'00', '11'}
        assert not unexpected, (
            f"Unexpected bitstrings on simulator '{backend_name}': {unexpected}"
        )
    else:
        # Real QPU: gate/readout errors will produce '01'/'10'.  Require that
        # the Bell signal (correct outcomes) is at least 70 % of all shots.
        signal = counts.get('00', 0) + counts.get('11', 0)
        fidelity = signal / total
        assert fidelity >= _QPU_BELL_FIDELITY_THRESHOLD, (
            f"Bell fidelity {fidelity:.1%} below threshold "
            f"{_QPU_BELL_FIDELITY_THRESHOLD:.0%} on '{backend_name}'. "
            f"Counts: {counts}"
        )


# ===========================================================================
# Layer 1 — BraketLocalBackend (no AWS credentials)
# ===========================================================================

@pytest.mark.braket_local
def test_local_backend_instantiates():
    """BraketLocalBackend can be created without AWS credentials."""
    backend = BraketLocalBackend(name="default")
    assert backend is not None
    assert backend.num_qubits > 0


@pytest.mark.braket_local
def test_local_bell_circuit(braket_backend, braket_backend_name):
    """
    Run a Bell circuit and verify counts.

    Simulators (local, SV1): only '00' and '11' allowed.
    Real QPUs (Ankaa-3, …): '01'/'10' are expected from hardware noise;
    we require ≥ 70 % of shots in the correct Bell outcomes.
    """
    from qiskit import QuantumCircuit, transpile

    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])

    transpiled = transpile(qc, backend=braket_backend, optimization_level=1)
    job = braket_backend.run(transpiled, shots=200)
    result = job.result()
    counts = result.get_counts()
    if isinstance(counts, list):
        counts = counts[0]

    counts = {k.replace(' ', ''): v for k, v in counts.items()}
    _assert_bell_counts(counts, shots=200, backend_name=braket_backend_name)


@pytest.mark.braket_local
def test_dynq_hypervisor_fake_backend(fake_backend):
    """
    DynQHypervisor discovers atomic units on a GenericBackendV2.

    BraketLocalBackend has no topology (coupling_map=None), so we use
    Qiskit's GenericBackendV2 (which has a proper coupling map) to test
    the allocation pipeline.  This isolates DynQ's topology logic from
    any specific cloud provider.
    """
    from dynQ import DynQHypervisor

    hypervisor = DynQHypervisor(
        fake_backend,
        auto_discover=True,
        discovery_params={
            'method': 'louvain',
            'resolution': 1.0,
            'min_size': 2,
            'max_size': 20,
        }
    )
    assert len(hypervisor.atomic_units) > 0, (
        "No atomic units discovered on GenericBackendV2 — community detection broken"
    )


@pytest.mark.braket_local
def test_dynq_hypervisor_braket_with_topology(braket_backend, braket_backend_name):
    """
    When the Braket backend exposes a coupling_map (SV1, Ankaa-3),
    DynQHypervisor should find atomic units.  Skip if running against
    BraketLocalBackend which has no topology.
    """
    from dynQ import DynQHypervisor

    if braket_backend.coupling_map is None:
        pytest.skip(
            f"'{braket_backend_name}' has no coupling_map — "
            "DynQ topology discovery requires a backend with known qubit connectivity. "
            "Re-run with --braket-backend sv1 or ankaa-3."
        )

    hypervisor = DynQHypervisor(
        braket_backend,
        auto_discover=True,
        discovery_params={'method': 'louvain', 'resolution': 1.0, 'min_size': 2, 'max_size': 20}
    )
    assert len(hypervisor.atomic_units) > 0, "No atomic units discovered on Braket backend"


@pytest.mark.braket_local
def test_combining_and_demux_local(braket_backend, braket_backend_name):
    """
    BackendRunBatchJob combining + demux works with BraketLocalBackend.

    Uses a manually-constructed AllocationResult so we can test the
    backend.run() → get_counts() → demultiplex_results() path without
    needing a real coupling_map.

    Two 2-qubit Bell circuits are packed into one Braket task covering
    qubits [0,1] and [2,3] respectively.
    """
    from qiskit import QuantumCircuit, transpile
    from dynQ.compiler.circuit_combiner import CircuitCombiner
    from dynQ.compiler.qiskit_backend import BackendRunBatchJob, _normalise_counts
    from dynQ.api.qvm_request import AllocationResult

    if braket_backend.num_qubits < 4:
        pytest.skip("Need ≥ 4 qubits to pack two 2-qubit circuits")

    def make_bell():
        qc = QuantumCircuit(2, 2)
        qc.h(0)
        qc.cx(0, 1)
        qc.measure([0, 1], [0, 1])
        return qc

    circuits = [make_bell(), make_bell()]

    # Build minimal AllocationResult objects (bypass DynQHypervisor since
    # BraketLocalBackend has no coupling_map for Louvain discovery).
    alloc0 = AllocationResult(
        program_id="bell_0",
        physical_qubits={0, 1},
    )
    alloc1 = AllocationResult(
        program_id="bell_1",
        physical_qubits={2, 3},
    )
    allocations = [alloc0, alloc1]

    # Combine circuits into one physical circuit.
    # add_barriers=False: Braket (SV1, QPUs) rejects 'barrier' in OpenQASM.
    combiner = CircuitCombiner(braket_backend.num_qubits)
    combined, clbit_counts = combiner.combine_circuits(circuits, allocations,
                                                       add_barriers=False)

    # Transpile and submit
    transpiled = transpile(combined, backend=braket_backend, optimization_level=0)
    raw_job = braket_backend.run(transpiled, shots=200)

    # Wrap in BackendRunBatchJob and retrieve demuxed results
    batch_job = BackendRunBatchJob(raw_job, clbit_counts, braket_backend)
    results = batch_job.result()

    assert len(results) == 2, f"Expected 2 result dicts, got {len(results)}"
    for i, counts in enumerate(results):
        _assert_bell_counts(counts, shots=200, backend_name=braket_backend_name)


# ===========================================================================
# Layer 2/3 — Remote backends (SV1, Ankaa-3)
# Automatically used when --braket-backend sv1 or ankaa-3 is passed.
# These reuse the same tests above via the braket_backend fixture.
# Add remote-only tests below if needed.
# ===========================================================================

@pytest.mark.braket_remote
@pytest.mark.integration
def test_remote_backend_available(braket_backend, braket_backend_name):
    """Smoke test: remote backend responds and has non-zero qubits."""
    if braket_backend_name == "local":
        pytest.skip("This test is for remote backends only")
    assert braket_backend.num_qubits > 0


@pytest.mark.braket_remote
@pytest.mark.integration
def test_full_sanity_check(braket_backend_name, request):
    """
    Runs run_bell_sanity_check() — the same function used interactively.
    Skipped automatically for local backend (it uses BraketProvider internally).
    """
    if braket_backend_name == "local":
        pytest.skip("run_bell_sanity_check uses BraketProvider; use sv1 or ankaa-3")

    profile = request.config.getoption("--aws-profile")
    region = request.config.getoption("--aws-region")

    from dynQ.benchmarks.run_dynq_braket_qasmbench import run_bell_sanity_check
    run_bell_sanity_check(
        backend_name=braket_backend_name,
        shots=100,
        profile=profile,
        region=region,
    )
