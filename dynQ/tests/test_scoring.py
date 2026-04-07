"""
Unit tests for dynQ/offline/scoring.py.

All six public functions are covered:
  score_atomic_unit, compute_uniformity, score_for_size,
  score_for_demand, rank_atomic_units_for_job, score_per_qubit
"""

import pytest
from dynQ.graph.hardware_graph import HardwareGraph, QubitProperties, CouplerProperties
from dynQ.offline.atomic_unit import AtomicUnit
from dynQ.offline.scoring import (
    score_atomic_unit,
    compute_uniformity,
    score_for_size,
    score_for_demand,
    rank_atomic_units_for_job,
    score_per_qubit,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_hw_graph(n_qubits=4, gate_error=0.01, readout_error=0.05, directed=False):
    """Line graph: 0—1—2—…—(n-1) with uniform error properties."""
    hw = HardwareGraph(directed=directed)
    for i in range(n_qubits):
        hw.add_qubit(i, QubitProperties(
            qubit_id=i,
            readout_error=readout_error,
            t1=100e-6,
            t2=80e-6,
        ))
    for i in range(n_qubits - 1):
        hw.add_coupler(i, i + 1, CouplerProperties(
            qubit_pair=(i, i + 1),
            gate_error=gate_error,
        ))
    return hw


def _make_atomic_unit(hw_graph, qubits, unit_id="unit_0", score=0.8):
    subgraph = hw_graph.induced_subgraph(qubits)
    return AtomicUnit(unit_id=unit_id, qubits=set(qubits), subgraph=subgraph, score=score)


# ---------------------------------------------------------------------------
# score_atomic_unit
# ---------------------------------------------------------------------------

class TestScoreAtomicUnit:
    def test_empty_qubits_returns_zero(self):
        hw = _make_hw_graph()
        assert score_atomic_unit(hw, set()) == 0.0

    def test_single_qubit_returns_positive(self):
        hw = _make_hw_graph()
        score = score_atomic_unit(hw, {0})
        # Single qubit: no edges, connectivity=0; but readout_score > 0
        assert 0.0 <= score <= 1.0

    def test_score_in_valid_range(self):
        hw = _make_hw_graph()
        score = score_atomic_unit(hw, {0, 1, 2})
        assert 0.0 <= score <= 1.0

    def test_lower_error_gives_higher_score(self):
        hw_good = _make_hw_graph(gate_error=0.001, readout_error=0.01)
        hw_bad = _make_hw_graph(gate_error=0.05, readout_error=0.20)
        qubits = {0, 1, 2}
        assert score_atomic_unit(hw_good, qubits) > score_atomic_unit(hw_bad, qubits)

    def test_custom_weights_respected(self):
        hw = _make_hw_graph()
        # Putting all weight on connectivity
        score_conn = score_atomic_unit(
            hw, {0, 1},
            weights={'connectivity': 1.0, 'gate_error': 0.0,
                     'readout_error': 0.0, 'uniformity': 0.0}
        )
        # Putting all weight on readout
        score_ro = score_atomic_unit(
            hw, {0, 1},
            weights={'connectivity': 0.0, 'gate_error': 0.0,
                     'readout_error': 1.0, 'uniformity': 0.0}
        )
        # Both valid
        assert 0.0 <= score_conn <= 1.0
        assert 0.0 <= score_ro <= 1.0
        # They should differ (connectivity vs readout weighted differently)
        assert score_conn != score_ro


# ---------------------------------------------------------------------------
# compute_uniformity
# ---------------------------------------------------------------------------

class TestComputeUniformity:
    def test_single_qubit_returns_one(self):
        hw = _make_hw_graph()
        assert compute_uniformity(hw, {0}) == 1.0

    def test_uniform_errors_gives_high_score(self):
        # All edges have exactly the same error → coefficient of variation = 0
        hw = _make_hw_graph(n_qubits=4, gate_error=0.01, readout_error=0.05)
        score = compute_uniformity(hw, {0, 1, 2, 3})
        assert score >= 0.9, f"Expected near-perfect uniformity, got {score}"

    def test_non_uniform_errors_gives_lower_score(self):
        hw = HardwareGraph(directed=False)
        for i in range(4):
            hw.add_qubit(i, QubitProperties(qubit_id=i, readout_error=0.05))
        # Deliberately varying gate errors
        hw.add_coupler(0, 1, CouplerProperties(qubit_pair=(0, 1), gate_error=0.001))
        hw.add_coupler(1, 2, CouplerProperties(qubit_pair=(1, 2), gate_error=0.10))
        hw.add_coupler(2, 3, CouplerProperties(qubit_pair=(2, 3), gate_error=0.001))

        uniform_hw = _make_hw_graph(n_qubits=4, gate_error=0.01)
        score_non_uniform = compute_uniformity(hw, {0, 1, 2, 3})
        score_uniform = compute_uniformity(uniform_hw, {0, 1, 2, 3})
        assert score_non_uniform < score_uniform

    def test_no_error_data_returns_one(self):
        hw = HardwareGraph(directed=False)
        for i in range(3):
            hw.add_qubit(i, QubitProperties(qubit_id=i))  # no error data
        # No coupler properties → no gate_errors collected
        score = compute_uniformity(hw, {0, 1, 2})
        assert score == 1.0


# ---------------------------------------------------------------------------
# score_for_size
# ---------------------------------------------------------------------------

class TestScoreForSize:
    def _unit(self, size, sc=0.8):
        hw = _make_hw_graph(n_qubits=max(size, 2))
        qubits = set(range(size))
        return _make_atomic_unit(hw, qubits, score=sc)

    def test_exact_match_returns_one(self):
        unit = self._unit(4)
        assert score_for_size(unit, target_size=4) == 1.0

    def test_unit_too_small_returns_zero(self):
        unit = self._unit(2)
        assert score_for_size(unit, target_size=4) == 0.0

    def test_unit_larger_than_needed_penalized(self):
        unit = self._unit(6)
        score = score_for_size(unit, target_size=4)
        assert 0.0 < score < 1.0

    def test_larger_excess_gives_lower_score(self):
        unit_small_excess = self._unit(5)
        unit_large_excess = self._unit(10)
        assert score_for_size(unit_small_excess, 4) > score_for_size(unit_large_excess, 4)


# ---------------------------------------------------------------------------
# score_for_demand
# ---------------------------------------------------------------------------

class TestScoreForDemand:
    def _unit(self, connectivity, score=0.8):
        hw = _make_hw_graph(n_qubits=4)
        qubits = {0, 1, 2, 3}
        subgraph = hw.induced_subgraph(qubits)
        unit = AtomicUnit(unit_id="u", qubits=qubits, subgraph=subgraph, score=score)
        # Override connectivity via metadata (scoring.py reads unit.connectivity)
        # AtomicUnit.connectivity delegates to subgraph.connectivity_score()
        # Instead, test via a real graph that produces the desired connectivity
        return unit

    def test_low_connectivity_returns_zero(self):
        # Single edge among 4 qubits → low connectivity
        hw = HardwareGraph(directed=False)
        for i in range(4):
            hw.add_qubit(i, QubitProperties(qubit_id=i, readout_error=0.05))
        hw.add_coupler(0, 1, CouplerProperties(qubit_pair=(0, 1), gate_error=0.01))
        qubits = {0, 1, 2, 3}
        subgraph = hw.induced_subgraph(qubits)
        unit = AtomicUnit(unit_id="u", qubits=qubits, subgraph=subgraph, score=0.8)
        # connectivity ~ 1/6 ≈ 0.17; required 0.5 → should return 0.0
        result = score_for_demand(unit, required_connectivity=0.5)
        assert result == 0.0

    def test_sufficient_connectivity_returns_positive(self):
        # Fully-connected 3-qubit graph → connectivity = 1.0
        hw = HardwareGraph(directed=False)
        for i in range(3):
            hw.add_qubit(i, QubitProperties(qubit_id=i, readout_error=0.05))
        hw.add_coupler(0, 1, CouplerProperties(qubit_pair=(0, 1), gate_error=0.01))
        hw.add_coupler(1, 2, CouplerProperties(qubit_pair=(1, 2), gate_error=0.01))
        hw.add_coupler(0, 2, CouplerProperties(qubit_pair=(0, 2), gate_error=0.01))
        qubits = {0, 1, 2}
        subgraph = hw.induced_subgraph(qubits)
        unit = AtomicUnit(unit_id="u", qubits=qubits, subgraph=subgraph, score=0.8)
        result = score_for_demand(unit, required_connectivity=0.5)
        assert result > 0.0

    def test_result_in_valid_range(self):
        hw = _make_hw_graph(n_qubits=3)
        qubits = {0, 1, 2}
        subgraph = hw.induced_subgraph(qubits)
        unit = AtomicUnit(unit_id="u", qubits=qubits, subgraph=subgraph, score=0.7)
        result = score_for_demand(unit, required_connectivity=0.1)
        assert 0.0 <= result <= 1.0


# ---------------------------------------------------------------------------
# rank_atomic_units_for_job
# ---------------------------------------------------------------------------

class TestRankAtomicUnitsForJob:
    def _build_units(self):
        hw = _make_hw_graph(n_qubits=8)
        u2 = _make_atomic_unit(hw, {0, 1},      unit_id="u2", score=0.9)
        u4 = _make_atomic_unit(hw, {2, 3, 4, 5}, unit_id="u4", score=0.8)
        u4b = _make_atomic_unit(hw, {4, 5, 6, 7}, unit_id="u4b", score=0.6)
        return hw, [u2, u4, u4b]

    def test_too_small_units_excluded(self):
        hw, units = self._build_units()
        all_free = set(range(8))
        ranked = rank_atomic_units_for_job(units, required_size=4, available_qubits=all_free)
        ids = [u.unit_id for u, _ in ranked]
        assert "u2" not in ids   # 2-qubit unit can't satisfy required_size=4

    def test_sorted_by_score_descending(self):
        hw, units = self._build_units()
        all_free = set(range(8))
        ranked = rank_atomic_units_for_job(units, required_size=4, available_qubits=all_free)
        scores = [s for _, s in ranked]
        assert scores == sorted(scores, reverse=True)

    def test_unavailable_qubits_excluded(self):
        hw, units = self._build_units()
        # Mark qubits {2,3,4,5} as used → u4 should be excluded
        available = set(range(8)) - {2, 3, 4, 5}
        ranked = rank_atomic_units_for_job(units, required_size=4, available_qubits=available)
        ids = [u.unit_id for u, _ in ranked]
        assert "u4" not in ids

    def test_empty_units_returns_empty(self):
        ranked = rank_atomic_units_for_job([], required_size=4, available_qubits=set(range(8)))
        assert ranked == []

    def test_no_available_qubits_returns_empty(self):
        hw, units = self._build_units()
        ranked = rank_atomic_units_for_job(units, required_size=4, available_qubits=set())
        assert ranked == []


# ---------------------------------------------------------------------------
# score_per_qubit
# ---------------------------------------------------------------------------

class TestScorePerQubit:
    def test_returns_score_divided_by_size(self):
        hw = _make_hw_graph(n_qubits=4)
        unit = _make_atomic_unit(hw, {0, 1, 2, 3}, score=0.8)
        expected = 0.8 / 4
        assert abs(score_per_qubit(unit) - expected) < 1e-9

    def test_larger_unit_lower_per_qubit(self):
        hw = _make_hw_graph(n_qubits=6)
        small = _make_atomic_unit(hw, {0, 1},       score=0.8)
        large = _make_atomic_unit(hw, {2, 3, 4, 5}, score=0.8)
        assert score_per_qubit(small) > score_per_qubit(large)
