"""
Unit tests for dynQ/online/allocation_state.py.

Covers AllocationState (all query + mutation methods) and AllocationHistory.
"""

import pytest
from dynQ.online.allocation_state import AllocationState, AllocationHistory
from dynQ.api.qvm_request import AllocationResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _result(program_id: str, qubits: set, score: float = 0.8) -> AllocationResult:
    return AllocationResult(program_id=program_id, physical_qubits=qubits, score=score)


def _state(n=8) -> AllocationState:
    return AllocationState(total_qubits=n)


# ---------------------------------------------------------------------------
# AllocationState — basic properties
# ---------------------------------------------------------------------------

class TestAllocationStateProperties:
    def test_initial_all_free(self):
        s = _state(8)
        assert s.num_free_qubits == 8
        assert s.num_used_qubits == 0
        assert s.utilization == 0.0

    def test_free_qubits_set(self):
        s = _state(4)
        assert s.free_qubits == {0, 1, 2, 3}

    def test_zero_qubits_utilization(self):
        s = AllocationState(total_qubits=0)
        assert s.utilization == 0.0


# ---------------------------------------------------------------------------
# AllocationState — is_available
# ---------------------------------------------------------------------------

class TestIsAvailable:
    def test_all_free_initially(self):
        s = _state(4)
        assert s.is_available({0, 1, 2, 3})

    def test_unavailable_after_allocation(self):
        s = _state(4)
        s.allocate(_result("p0", {0, 1}))
        assert not s.is_available({0, 1})
        assert not s.is_available({1, 2})   # overlap with qubit 1
        assert s.is_available({2, 3})        # fully free

    def test_empty_set_is_available(self):
        s = _state(4)
        assert s.is_available(set())


# ---------------------------------------------------------------------------
# AllocationState — allocate / deallocate
# ---------------------------------------------------------------------------

class TestAllocateDeallocate:
    def test_allocate_success(self):
        s = _state(4)
        ok = s.allocate(_result("p0", {0, 1}))
        assert ok is True
        assert s.num_used_qubits == 2
        assert s.num_free_qubits == 2

    def test_allocate_conflict_returns_false(self):
        s = _state(4)
        s.allocate(_result("p0", {0, 1}))
        ok = s.allocate(_result("p1", {1, 2}))   # qubit 1 already used
        assert ok is False
        assert len(s.allocations) == 1

    def test_allocate_duplicate_program_id_raises(self):
        s = _state(4)
        s.allocate(_result("p0", {0, 1}))
        with pytest.raises(ValueError, match="already allocated"):
            s.allocate(_result("p0", {2, 3}))

    def test_deallocate_returns_allocation(self):
        s = _state(4)
        ar = _result("p0", {0, 1})
        s.allocate(ar)
        removed = s.deallocate("p0")
        assert removed.program_id == "p0"
        assert s.num_used_qubits == 0

    def test_deallocate_frees_qubits(self):
        s = _state(4)
        s.allocate(_result("p0", {0, 1}))
        s.deallocate("p0")
        assert s.is_available({0, 1})

    def test_deallocate_nonexistent_returns_none(self):
        s = _state(4)
        assert s.deallocate("nonexistent") is None

    def test_deallocate_all(self):
        s = _state(8)
        s.allocate(_result("p0", {0, 1}))
        s.allocate(_result("p1", {2, 3}))
        s.deallocate_all()
        assert s.num_used_qubits == 0
        assert len(s.allocations) == 0

    def test_utilization_after_allocation(self):
        s = _state(4)
        s.allocate(_result("p0", {0, 1}))
        assert s.utilization == pytest.approx(0.5)

    def test_reallocation_after_deallocation(self):
        s = _state(4)
        s.allocate(_result("p0", {0, 1}))
        s.deallocate("p0")
        ok = s.allocate(_result("p1", {0, 1}))  # same qubits, new id
        assert ok is True


# ---------------------------------------------------------------------------
# AllocationState — query methods
# ---------------------------------------------------------------------------

class TestQueryMethods:
    def _populated_state(self):
        s = _state(8)
        s.allocate(_result("p0", {0, 1}))
        s.allocate(_result("p1", {4, 5, 6}))
        return s

    def test_get_allocation_found(self):
        s = self._populated_state()
        ar = s.get_allocation("p0")
        assert ar is not None
        assert ar.program_id == "p0"

    def test_get_allocation_not_found(self):
        s = self._populated_state()
        assert s.get_allocation("unknown") is None

    def test_get_program_on_qubit_allocated(self):
        s = self._populated_state()
        assert s.get_program_on_qubit(0) == "p0"
        assert s.get_program_on_qubit(5) == "p1"

    def test_get_program_on_qubit_free(self):
        s = self._populated_state()
        assert s.get_program_on_qubit(2) is None

    def test_get_conflicting_programs_overlap(self):
        s = self._populated_state()
        conflicts = s.get_conflicting_programs({1, 4})   # overlaps p0 AND p1
        assert conflicts == {"p0", "p1"}

    def test_get_conflicting_programs_no_overlap(self):
        s = self._populated_state()
        conflicts = s.get_conflicting_programs({2, 3})   # all free
        assert conflicts == set()

    def test_get_stats_structure(self):
        s = self._populated_state()
        stats = s.get_stats()
        assert stats['total_qubits'] == 8
        assert stats['num_allocations'] == 2
        assert stats['utilization'] == pytest.approx(5 / 8)
        assert 'p0' in stats['allocated_programs']
        assert 'p1' in stats['allocated_programs']

    def test_reset_clears_state(self):
        s = self._populated_state()
        s.reset()
        assert s.num_used_qubits == 0
        assert s.get_allocation("p0") is None


# ---------------------------------------------------------------------------
# AllocationHistory
# ---------------------------------------------------------------------------

class TestAllocationHistory:
    def test_record_allocation(self):
        h = AllocationHistory()
        h.record_allocation(_result("p0", {0, 1}, score=0.9))
        assert len(h.history) == 1
        assert h.history[0]['type'] == 'allocate'
        assert h.history[0]['program_id'] == 'p0'
        assert h.history[0]['score'] == 0.9

    def test_record_deallocation(self):
        h = AllocationHistory()
        h.record_deallocation("p0", {0, 1})
        assert h.history[0]['type'] == 'deallocate'
        assert h.history[0]['num_qubits'] == 2

    def test_record_failed_allocation(self):
        h = AllocationHistory()
        h.record_failed_allocation("p0", "no free units")
        assert h.history[0]['type'] == 'failed_allocation'
        assert 'no free units' in h.history[0]['reason']

    def test_get_summary_counts(self):
        h = AllocationHistory()
        h.record_allocation(_result("p0", {0}))
        h.record_allocation(_result("p1", {1}))
        h.record_failed_allocation("p2", "busy")
        h.record_deallocation("p0", {0})
        s = h.get_summary()
        assert s['total_allocations'] == 2
        assert s['total_deallocations'] == 1
        assert s['total_failures'] == 1
        assert s['success_rate'] == pytest.approx(2 / 3)

    def test_get_summary_empty(self):
        h = AllocationHistory()
        s = h.get_summary()
        assert s['total_allocations'] == 0
        assert s['success_rate'] == 0.0

    def test_clear(self):
        h = AllocationHistory()
        h.record_allocation(_result("p0", {0}))
        h.clear()
        assert h.history == []
