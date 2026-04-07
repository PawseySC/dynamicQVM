"""
Atomic unit representation for discovered hardware regions.
"""

from dataclasses import dataclass, field
from typing import Set, Dict, Any
from ..graph.hardware_graph import HardwareGraph


@dataclass
class AtomicUnit:
    """
    A discovered atomic unit (non-overlapping region) from offline analysis.

    Atomic units are discovered through community detection and pattern analysis,
    and represent candidate regions for QVM allocation.
    """

    unit_id: str
    qubits: Set[int]
    subgraph: HardwareGraph
    score: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """Validate atomic unit after initialization."""
        if not self.qubits:
            raise ValueError("AtomicUnit must contain at least one qubit")

        # Ensure subgraph qubits match qubits set
        if self.subgraph.qubits != self.qubits:
            # If subgraph has different qubits, extract correct induced subgraph
            # This handles cases where subgraph wasn't properly extracted
            pass  # Allow for now, but could add validation

    @property
    def size(self) -> int:
        """Number of qubits in this atomic unit."""
        return len(self.qubits)

    @property
    def avg_gate_error(self) -> float:
        """Average two-qubit gate error for this unit."""
        return self.subgraph.avg_gate_error()

    @property
    def avg_readout_error(self) -> float:
        """Average readout error for this unit."""
        return self.subgraph.avg_readout_error()

    @property
    def connectivity(self) -> float:
        """Edge density (connectivity score) for this unit."""
        return self.subgraph.connectivity_score()

    @property
    def is_connected(self) -> bool:
        """Whether this atomic unit forms a connected subgraph."""
        return self.subgraph.is_connected()

    @property
    def num_couplers(self) -> int:
        """Number of two-qubit couplers in this unit."""
        return self.subgraph.num_couplers

    def overlaps_with(self, other: 'AtomicUnit') -> bool:
        """
        Check if this atomic unit overlaps with another.

        Args:
            other: Another AtomicUnit to check against

        Returns:
            True if any qubits are shared
        """
        return bool(self.qubits & other.qubits)

    def distance_to(self, other: 'AtomicUnit') -> int:
        """
        Compute minimum distance between this unit and another.

        Returns the minimum number of edges needed to connect the two units,
        or -1 if they cannot be connected.

        Args:
            other: Another AtomicUnit

        Returns:
            Minimum edge distance, or -1 if unreachable
        """
        # This would require access to the full hardware graph
        # For now, return -1 if no overlap, 0 if overlap
        if self.overlaps_with(other):
            return 0

        # Would need full graph to compute actual distance
        return -1  # Placeholder

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert AtomicUnit to dictionary for serialization.

        Returns:
            Dictionary representation suitable for JSON
        """
        return {
            'unit_id': self.unit_id,
            'qubits': list(self.qubits),
            'score': self.score,
            'size': self.size,
            'avg_gate_error': self.avg_gate_error,
            'avg_readout_error': self.avg_readout_error,
            'connectivity': self.connectivity,
            'is_connected': self.is_connected,
            'num_couplers': self.num_couplers,
            'metadata': self.metadata,
            'subgraph_config': self.subgraph.to_config()
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'AtomicUnit':
        """
        Create AtomicUnit from dictionary.

        Args:
            data: Dictionary representation (from to_dict)

        Returns:
            Reconstructed AtomicUnit
        """
        subgraph = HardwareGraph.from_config(data['subgraph_config'])

        return cls(
            unit_id=data['unit_id'],
            qubits=set(data['qubits']),
            subgraph=subgraph,
            score=data.get('score', 0.0),
            metadata=data.get('metadata', {})
        )

    def __repr__(self) -> str:
        return (f"AtomicUnit(id='{self.unit_id}', size={self.size}, "
                f"score={self.score:.4f}, connected={self.is_connected})")

    def __hash__(self) -> int:
        """Make AtomicUnit hashable based on unit_id."""
        return hash(self.unit_id)

    def __eq__(self, other) -> bool:
        """Compare AtomicUnits by unit_id."""
        if not isinstance(other, AtomicUnit):
            return False
        return self.unit_id == other.unit_id
