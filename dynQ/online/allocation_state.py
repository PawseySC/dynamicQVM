"""
Allocation state tracking for the hypervisor.
"""

from typing import Set, Dict, Optional, List
from dataclasses import dataclass, field
from ..api.qvm_request import AllocationResult


@dataclass
class AllocationState:
    """
    Tracks the current allocation state of the hardware.

    Maintains information about which qubits are allocated to which programs.
    """

    total_qubits: int
    used_qubits: Set[int] = field(default_factory=set)
    allocations: Dict[str, AllocationResult] = field(default_factory=dict)

    def __post_init__(self):
        """Initialize free qubits set."""
        self._all_qubits = set(range(self.total_qubits))

    @property
    def free_qubits(self) -> Set[int]:
        """Set of currently available (unallocated) qubits."""
        return self._all_qubits - self.used_qubits

    @property
    def num_free_qubits(self) -> int:
        """Number of available qubits."""
        return len(self.free_qubits)

    @property
    def num_used_qubits(self) -> int:
        """Number of allocated qubits."""
        return len(self.used_qubits)

    @property
    def utilization(self) -> float:
        """Fraction of qubits currently in use."""
        return self.num_used_qubits / self.total_qubits if self.total_qubits > 0 else 0.0

    def is_available(self, qubits: Set[int]) -> bool:
        """
        Check if a set of qubits is available for allocation.

        Args:
            qubits: Set of qubit IDs to check

        Returns:
            True if all qubits are currently free
        """
        return qubits.issubset(self.free_qubits)

    def allocate(self, allocation: AllocationResult) -> bool:
        """
        Allocate qubits to a program.

        Args:
            allocation: AllocationResult describing the allocation

        Returns:
            True if successful, False if qubits not available
        """
        # Check if qubits are available
        if not self.is_available(allocation.physical_qubits):
            return False

        # Check for duplicate program_id
        if allocation.program_id in self.allocations:
            raise ValueError(f"Program {allocation.program_id} already allocated")

        # Perform allocation
        self.used_qubits.update(allocation.physical_qubits)
        self.allocations[allocation.program_id] = allocation

        return True

    def deallocate(self, program_id: str) -> Optional[AllocationResult]:
        """
        Deallocate qubits from a program.

        Args:
            program_id: ID of the program to deallocate

        Returns:
            The removed AllocationResult, or None if not found
        """
        if program_id not in self.allocations:
            return None

        # Get allocation
        allocation = self.allocations.pop(program_id)

        # Free qubits
        self.used_qubits -= allocation.physical_qubits

        return allocation

    def deallocate_all(self):
        """Deallocate all programs and free all qubits."""
        self.used_qubits.clear()
        self.allocations.clear()

    def get_allocation(self, program_id: str) -> Optional[AllocationResult]:
        """
        Get allocation result for a program.

        Args:
            program_id: ID of the program

        Returns:
            AllocationResult if allocated, None otherwise
        """
        return self.allocations.get(program_id)

    def get_program_on_qubit(self, qubit_id: int) -> Optional[str]:
        """
        Find which program (if any) is allocated to a specific qubit.

        Args:
            qubit_id: Physical qubit ID

        Returns:
            Program ID if qubit is allocated, None otherwise
        """
        for program_id, allocation in self.allocations.items():
            if qubit_id in allocation.physical_qubits:
                return program_id
        return None

    def get_conflicting_programs(self, qubits: Set[int]) -> Set[str]:
        """
        Find programs that would conflict with allocating the given qubits.

        Args:
            qubits: Set of qubit IDs to check

        Returns:
            Set of program IDs that use any of the given qubits
        """
        conflicts = set()
        for program_id, allocation in self.allocations.items():
            if allocation.physical_qubits & qubits:  # Any overlap
                conflicts.add(program_id)
        return conflicts

    def get_stats(self) -> Dict[str, any]:
        """
        Get current allocation statistics.

        Returns:
            Dictionary with allocation metrics
        """
        return {
            'total_qubits': self.total_qubits,
            'used_qubits': self.num_used_qubits,
            'free_qubits': self.num_free_qubits,
            'utilization': self.utilization,
            'num_allocations': len(self.allocations),
            'allocated_programs': list(self.allocations.keys()),
        }

    def reset(self):
        """Reset allocation state to initial (all free)."""
        self.deallocate_all()

    def __repr__(self) -> str:
        return (f"AllocationState(total={self.total_qubits}, "
                f"used={self.num_used_qubits}, "
                f"free={self.num_free_qubits}, "
                f"programs={len(self.allocations)})")


class AllocationHistory:
    """
    Track history of allocations for analysis and debugging.
    """

    def __init__(self):
        """Initialize empty history."""
        self.history: List[Dict[str, any]] = []

    def record_allocation(self, allocation: AllocationResult):
        """
        Record an allocation event.

        Args:
            allocation: The allocation that was made
        """
        event = {
            'type': 'allocate',
            'program_id': allocation.program_id,
            'qubits': list(allocation.physical_qubits),
            'num_qubits': allocation.num_qubits,
            'score': allocation.score,
        }
        self.history.append(event)

    def record_deallocation(self, program_id: str, qubits: Set[int]):
        """
        Record a deallocation event.

        Args:
            program_id: Program being deallocated
            qubits: Qubits being freed
        """
        event = {
            'type': 'deallocate',
            'program_id': program_id,
            'qubits': list(qubits),
            'num_qubits': len(qubits),
        }
        self.history.append(event)

    def record_failed_allocation(self, program_id: str, reason: str):
        """
        Record a failed allocation attempt.

        Args:
            program_id: Program that failed to allocate
            reason: Reason for failure
        """
        event = {
            'type': 'failed_allocation',
            'program_id': program_id,
            'reason': reason,
        }
        self.history.append(event)

    def get_summary(self) -> Dict[str, any]:
        """
        Get summary statistics of allocation history.

        Returns:
            Dictionary with summary metrics
        """
        allocations = [e for e in self.history if e['type'] == 'allocate']
        deallocations = [e for e in self.history if e['type'] == 'deallocate']
        failures = [e for e in self.history if e['type'] == 'failed_allocation']

        return {
            'total_allocations': len(allocations),
            'total_deallocations': len(deallocations),
            'total_failures': len(failures),
            'success_rate': len(allocations) / (len(allocations) + len(failures))
                           if (allocations or failures) else 0.0,
        }

    def clear(self):
        """Clear allocation history."""
        self.history.clear()
