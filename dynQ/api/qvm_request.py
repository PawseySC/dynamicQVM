"""
QVM request specifications and program graph representation.
"""

from dataclasses import dataclass, field
from typing import Optional, Dict, Any, Set
import networkx as nx
from qiskit import QuantumCircuit


@dataclass
class LogicalQVMRequest:
    """
    Specification for a logical QVM allocation request.

    This represents what a user/program needs from the hypervisor.
    """

    program_id: str
    circuit: QuantumCircuit

    # Logical requirements
    n_qubits: Optional[int] = None  # Inferred from circuit if None

    # Desired logical connectivity (None = auto-detect from circuit)
    logical_graph: Optional[nx.Graph] = None

    # Soft constraints (preferences, not hard requirements)
    max_avg_2q_error: Optional[float] = None
    max_readout_error: Optional[float] = None
    min_connectivity: float = 0.5  # Minimum edge density
    priority: int = 0  # Higher priority = scheduled first
    noise_sensitive: bool = False  # Prefer lower-error regions

    # Additional metadata
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """Validate and infer missing fields."""
        # Infer n_qubits from circuit if not specified
        if self.n_qubits is None:
            self.n_qubits = self.circuit.num_qubits

        # Build program interaction graph if not provided
        if self.logical_graph is None:
            self.logical_graph = self._build_program_graph()

    def _build_program_graph(self) -> nx.Graph:
        """
        Build program interaction graph from circuit.

        Returns:
            Graph where nodes are logical qubits and edges are two-qubit gates
        """
        graph = nx.Graph()

        # Add all qubits as nodes
        for i in range(self.n_qubits):
            graph.add_node(i)

        # Add edges for two-qubit gates
        for instruction in self.circuit.data:
            qubits = instruction.qubits
            if len(qubits) == 2:
                # Get qubit indices
                q1_idx = self.circuit.qubits.index(qubits[0])
                q2_idx = self.circuit.qubits.index(qubits[1])

                # Add or update edge weight (number of interactions)
                if graph.has_edge(q1_idx, q2_idx):
                    graph[q1_idx][q2_idx]['weight'] += 1
                else:
                    graph.add_edge(q1_idx, q2_idx, weight=1)

        return graph

    @property
    def program_graph(self) -> nx.Graph:
        """Program interaction graph (alias for logical_graph)."""
        return self.logical_graph

    @property
    def num_qubits(self) -> int:
        """Number of qubits needed."""
        return self.n_qubits

    @property
    def num_clbits(self) -> int:
        """Number of classical bits in the circuit."""
        return self.circuit.num_clbits

    @property
    def num_interactions(self) -> int:
        """Total number of two-qubit interactions."""
        return sum(
            data.get('weight', 1)
            for _, _, data in self.logical_graph.edges(data=True)
        )

    @property
    def required_connectivity(self) -> float:
        """
        Required connectivity based on program graph.

        Returns edge density of the program interaction graph.
        """
        n = self.logical_graph.number_of_nodes()
        if n <= 1:
            return 0.0

        m = self.logical_graph.number_of_edges()
        max_edges = n * (n - 1) / 2

        return m / max_edges if max_edges > 0 else 0.0

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert to dictionary for serialization.

        Returns:
            Dictionary representation
        """
        return {
            'program_id': self.program_id,
            'n_qubits': self.n_qubits,
            'num_clbits': self.num_clbits,
            'min_connectivity': self.min_connectivity,
            'priority': self.priority,
            'noise_sensitive': self.noise_sensitive,
            'max_avg_2q_error': self.max_avg_2q_error,
            'max_readout_error': self.max_readout_error,
            'num_interactions': self.num_interactions,
            'required_connectivity': self.required_connectivity,
            'metadata': self.metadata,
        }

    def __repr__(self) -> str:
        return (f"LogicalQVMRequest(id='{self.program_id}', "
                f"qubits={self.n_qubits}, priority={self.priority})")


@dataclass
class AllocationResult:
    """
    Result of allocating a program to a physical region.
    """

    program_id: str
    physical_qubits: Set[int]
    hw_graph: Optional[any] = None  # HardwareGraph type (avoiding circular import)

    # Optional mapping (logical qubit index -> physical qubit id)
    mapping: Optional[Dict[int, int]] = None

    # Metadata about the allocation
    atomic_units_used: list = field(default_factory=list)
    score: float = 0.0
    allocation_time: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def num_qubits(self) -> int:
        """Number of qubits allocated."""
        return len(self.physical_qubits)

    @property
    def qubit_list(self) -> list:
        """Physical qubits as sorted list."""
        return sorted(list(self.physical_qubits))

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert to dictionary for serialization.

        Returns:
            Dictionary representation
        """
        return {
            'program_id': self.program_id,
            'physical_qubits': list(self.physical_qubits),
            'num_qubits': self.num_qubits,
            'mapping': self.mapping,
            'atomic_units_used': self.atomic_units_used,
            'score': self.score,
            'allocation_time': self.allocation_time,
            'metadata': self.metadata,
        }

    def __repr__(self) -> str:
        return (f"AllocationResult(program='{self.program_id}', "
                f"qubits={self.num_qubits}, score={self.score:.4f})")
