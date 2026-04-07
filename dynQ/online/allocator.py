"""
QVM allocator for assigning programs to physical regions.
"""

from typing import List, Optional, Set, Dict
import time

from ..graph.hardware_graph import HardwareGraph
from ..offline.atomic_unit import AtomicUnit
from ..offline.scoring import rank_atomic_units_for_job
from ..api.qvm_request import LogicalQVMRequest, AllocationResult
from .allocation_state import AllocationState


class QVMAllocator:
    """
    Allocates logical QVM requests to physical hardware regions.

    Uses discovered atomic units to find suitable regions for each program.
    """

    def __init__(
        self,
        hw_graph: HardwareGraph,
        atomic_units: List[AtomicUnit],
        allocation_state: Optional[AllocationState] = None
    ):
        """
        Initialize allocator.

        Args:
            hw_graph: Full hardware graph
            atomic_units: Discovered atomic units (from offline analysis)
            allocation_state: Allocation state tracker (created if None)
        """
        self.hw_graph = hw_graph
        self.atomic_units = atomic_units

        if allocation_state is None:
            allocation_state = AllocationState(total_qubits=hw_graph.num_qubits)

        self.allocation_state = allocation_state

    def allocate(
        self,
        request: LogicalQVMRequest,
        strategy: str = 'best_fit'
    ) -> Optional[AllocationResult]:
        """
        Allocate a QVM region for a program request.

        Args:
            request: Logical QVM request
            strategy: Allocation strategy:
                - 'best_fit': Best quality unit that fits
                - 'first_fit': First unit that fits
                - 'smallest_fit': Smallest unit that fits (minimize waste)

        Returns:
            AllocationResult if successful, None if allocation failed
        """
        start_time = time.time()

        # Rank atomic units by suitability
        candidates = rank_atomic_units_for_job(
            atomic_units=self.atomic_units,
            required_size=request.n_qubits,
            available_qubits=self.allocation_state.free_qubits,
            min_connectivity=request.min_connectivity
        )

        if not candidates:
            # No suitable atomic units available
            return None

        # Select unit based on strategy
        if strategy == 'best_fit':
            # Highest score
            selected_unit, score = candidates[0]

        elif strategy == 'first_fit':
            # First available (already sorted by score)
            selected_unit, score = candidates[0]

        elif strategy == 'smallest_fit':
            # Smallest unit that fits (minimize waste)
            candidates.sort(key=lambda x: x[0].size)
            selected_unit, score = candidates[0]

        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        # Create allocation result
        allocation = AllocationResult(
            program_id=request.program_id,
            physical_qubits=selected_unit.qubits.copy(),
            hw_graph=selected_unit.subgraph,
            atomic_units_used=[selected_unit.unit_id],
            score=score,
            allocation_time=time.time() - start_time,
            metadata={
                'request': request.to_dict(),
                'strategy': strategy,
                'unit_size': selected_unit.size,
                'required_size': request.n_qubits,
            }
        )

        # Attempt to allocate
        success = self.allocation_state.allocate(allocation)

        return allocation if success else None

    def allocate_batch(
        self,
        requests: List[LogicalQVMRequest],
        strategy: str = 'best_fit',
        priority_sort: bool = True
    ) -> List[AllocationResult]:
        """
        Allocate multiple requests in batch.

        Args:
            requests: List of logical QVM requests
            strategy: Allocation strategy (same as allocate())
            priority_sort: Whether to sort by priority first

        Returns:
            List of AllocationResult objects (successful allocations only)
        """
        # Sort by priority if requested
        if priority_sort:
            requests = sorted(requests, key=lambda r: r.priority, reverse=True)

        allocations = []

        for request in requests:
            allocation = self.allocate(request, strategy=strategy)
            if allocation:
                allocations.append(allocation)

        return allocations

    def deallocate(self, program_id: str) -> bool:
        """
        Deallocate a program and free its qubits.

        Args:
            program_id: ID of the program to deallocate

        Returns:
            True if successful, False if program not found
        """
        result = self.allocation_state.deallocate(program_id)
        return result is not None

    def deallocate_all(self):
        """Deallocate all programs."""
        self.allocation_state.deallocate_all()

    def get_allocation(self, program_id: str) -> Optional[AllocationResult]:
        """
        Get allocation result for a program.

        Args:
            program_id: ID of the program

        Returns:
            AllocationResult if allocated, None otherwise
        """
        return self.allocation_state.get_allocation(program_id)

    def get_available_capacity(self) -> Dict[str, any]:
        """
        Get current allocation capacity information.

        Returns:
            Dictionary with capacity metrics
        """
        free_units = [
            unit for unit in self.atomic_units
            if self.allocation_state.is_available(unit.qubits)
        ]

        return {
            'free_qubits': self.allocation_state.num_free_qubits,
            'used_qubits': self.allocation_state.num_used_qubits,
            'utilization': self.allocation_state.utilization,
            'available_atomic_units': len(free_units),
            'total_atomic_units': len(self.atomic_units),
            'largest_free_unit': max((u.size for u in free_units), default=0),
        }

    @property
    def num_allocations(self) -> int:
        """Number of currently active allocations."""
        return len(self.allocation_state.allocations)

    @property
    def utilization(self) -> float:
        """Current qubit utilization."""
        return self.allocation_state.utilization

    def __repr__(self) -> str:
        return (f"QVMAllocator(atomic_units={len(self.atomic_units)}, "
                f"allocations={self.num_allocations}, "
                f"utilization={self.utilization:.2%})")
