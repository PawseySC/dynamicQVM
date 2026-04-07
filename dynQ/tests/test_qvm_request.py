"""
Unit tests for dynQ/api/qvm_request.py.

Covers LogicalQVMRequest and AllocationResult — previously 0% tested.
"""

import pytest
from qiskit import QuantumCircuit
from dynQ.api.qvm_request import LogicalQVMRequest, AllocationResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _bell() -> QuantumCircuit:
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    return qc


def _single_qubit() -> QuantumCircuit:
    qc = QuantumCircuit(1, 1)
    qc.h(0)
    qc.measure(0, 0)
    return qc


def _multi_interaction() -> QuantumCircuit:
    """3-qubit circuit with 3 two-qubit gates: 0-1, 1-2, 0-2."""
    qc = QuantumCircuit(3, 3)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.cx(0, 2)
    qc.measure_all()
    return qc


# ---------------------------------------------------------------------------
# LogicalQVMRequest
# ---------------------------------------------------------------------------

class TestLogicalQVMRequest:
    def test_n_qubits_inferred_from_circuit(self):
        req = LogicalQVMRequest(program_id="p0", circuit=_bell())
        assert req.num_qubits == 2

    def test_explicit_n_qubits_respected(self):
        req = LogicalQVMRequest(program_id="p0", circuit=_bell(), n_qubits=2)
        assert req.num_qubits == 2

    def test_num_clbits(self):
        req = LogicalQVMRequest(program_id="p0", circuit=_bell())
        assert req.num_clbits == 2

    def test_single_qubit_circuit(self):
        req = LogicalQVMRequest(program_id="p0", circuit=_single_qubit())
        assert req.num_qubits == 1
        assert req.num_clbits == 1

    def test_program_graph_built_from_bell(self):
        req = LogicalQVMRequest(program_id="p0", circuit=_bell())
        g = req.program_graph
        assert g.number_of_nodes() == 2
        assert g.number_of_edges() == 1          # one CX → one edge
        assert g.has_edge(0, 1)

    def test_program_graph_multi_interaction(self):
        req = LogicalQVMRequest(program_id="p0", circuit=_multi_interaction())
        g = req.program_graph
        # 3 qubits, 3 edges (0-1, 1-2, 0-2)
        assert g.number_of_nodes() == 3
        assert g.number_of_edges() == 3

    def test_repeated_cx_increments_weight(self):
        qc = QuantumCircuit(2)
        qc.cx(0, 1)
        qc.cx(0, 1)   # second interaction on same pair
        req = LogicalQVMRequest(program_id="p0", circuit=qc)
        g = req.program_graph
        assert g[0][1]['weight'] == 2

    def test_num_interactions_bell(self):
        req = LogicalQVMRequest(program_id="p0", circuit=_bell())
        assert req.num_interactions == 1

    def test_num_interactions_multi(self):
        req = LogicalQVMRequest(program_id="p0", circuit=_multi_interaction())
        assert req.num_interactions == 3

    def test_required_connectivity_bell(self):
        req = LogicalQVMRequest(program_id="p0", circuit=_bell())
        # 2-node graph, 1 edge of 1 possible → 1.0
        assert req.required_connectivity == pytest.approx(1.0)

    def test_required_connectivity_single_qubit(self):
        req = LogicalQVMRequest(program_id="p0", circuit=_single_qubit())
        # 1-node graph, 0 possible edges → 0.0
        assert req.required_connectivity == 0.0

    def test_required_connectivity_partial(self):
        req = LogicalQVMRequest(program_id="p0", circuit=_multi_interaction())
        # 3-node complete graph → 3/3 = 1.0
        assert req.required_connectivity == pytest.approx(1.0)

    def test_required_connectivity_sparse(self):
        # Line circuit 0→1→2 (2 edges, 3 possible for 3 qubits)
        qc = QuantumCircuit(3)
        qc.cx(0, 1)
        qc.cx(1, 2)
        req = LogicalQVMRequest(program_id="p0", circuit=qc)
        assert req.required_connectivity == pytest.approx(2 / 3)

    def test_to_dict_keys(self):
        req = LogicalQVMRequest(program_id="bell", circuit=_bell(), priority=2)
        d = req.to_dict()
        assert d['program_id'] == 'bell'
        assert d['n_qubits'] == 2
        assert d['priority'] == 2
        assert 'required_connectivity' in d
        assert 'num_interactions' in d

    def test_program_graph_alias(self):
        req = LogicalQVMRequest(program_id="p0", circuit=_bell())
        assert req.program_graph is req.logical_graph

    def test_repr(self):
        req = LogicalQVMRequest(program_id="bell", circuit=_bell())
        r = repr(req)
        assert 'bell' in r
        assert '2' in r


# ---------------------------------------------------------------------------
# AllocationResult
# ---------------------------------------------------------------------------

class TestAllocationResult:
    def test_num_qubits(self):
        ar = AllocationResult(program_id="p0", physical_qubits={0, 1, 2, 3})
        assert ar.num_qubits == 4

    def test_qubit_list_sorted(self):
        ar = AllocationResult(program_id="p0", physical_qubits={3, 1, 4, 0})
        assert ar.qubit_list == [0, 1, 3, 4]

    def test_default_score_zero(self):
        ar = AllocationResult(program_id="p0", physical_qubits={0})
        assert ar.score == 0.0

    def test_custom_score(self):
        ar = AllocationResult(program_id="p0", physical_qubits={0}, score=0.75)
        assert ar.score == 0.75

    def test_to_dict_contains_expected_keys(self):
        ar = AllocationResult(program_id="p0", physical_qubits={0, 1}, score=0.9)
        d = ar.to_dict()
        assert d['program_id'] == 'p0'
        assert d['num_qubits'] == 2
        assert set(d['physical_qubits']) == {0, 1}
        assert d['score'] == 0.9

    def test_repr(self):
        ar = AllocationResult(program_id="prog_x", physical_qubits={0, 1})
        r = repr(ar)
        assert 'prog_x' in r
