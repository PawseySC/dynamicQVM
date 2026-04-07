"""
Main DynQ Hypervisor class.

This is the primary user-facing API for the dynQ system.
"""

from typing import List, Optional, Dict, Any
from qiskit import QuantumCircuit

from ..graph.hardware_graph import HardwareGraph
from ..offline import discover_atomic_units, AtomicUnit
from ..online import QVMAllocator, AllocationState
from ..compiler import QiskitBackendRunner
from .qvm_request import LogicalQVMRequest, AllocationResult


class DynQHypervisor:
    """
    Main hypervisor class for topology-agnostic QVM allocation.

    Coordinates offline atomic unit discovery, online allocation,
    and circuit execution on quantum backends.
    """

    def __init__(
        self,
        backend,
        atomic_units: Optional[List[AtomicUnit]] = None,
        auto_discover: bool = True,
        discovery_params: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize DynQ Hypervisor.

        Args:
            backend: Qiskit backend (e.g., from IBM Quantum or AWS Braket)
            atomic_units: Pre-discovered atomic units (None to discover)
            auto_discover: Whether to automatically discover units if not provided
            discovery_params: Parameters for atomic unit discovery
        """
        self.backend = backend

        # Create hardware graph from backend
        self.hw_graph = HardwareGraph.from_qiskit_backend(backend)

        # Discover or use provided atomic units
        if atomic_units is None and auto_discover:
            if discovery_params is None:
                discovery_params = {}
            self.atomic_units = self.discover_atomic_units(**discovery_params)
        else:
            self.atomic_units = atomic_units or []

        # Initialize allocation state — use hw_graph.num_qubits which
        # reflects the effective device limit (after filtering inactive
        # positions discovered by HardwareGraph.from_qiskit_backend).
        self.allocation_state = AllocationState(total_qubits=self.hw_graph.num_qubits)

        # Initialize allocator
        self.allocator = QVMAllocator(
            hw_graph=self.hw_graph,
            atomic_units=self.atomic_units,
            allocation_state=self.allocation_state
        )

        # Initialize backend runner
        self.runner = QiskitBackendRunner(backend)


    def discover_atomic_units(
        self,
        method: str = 'louvain',
        resolution: float = 1.0,
        min_size: int = 3,
        max_size: int = 50,
        **kwargs
    ) -> List[AtomicUnit]:
        """
        Discover atomic units from the hardware graph.

        Args:
            method: Community detection method
            resolution: Resolution parameter for community detection
            min_size: Minimum qubits per atomic unit
            max_size: Maximum qubits per atomic unit
            **kwargs: Additional discovery parameters

        Returns:
            List of discovered AtomicUnit objects
        """
        return discover_atomic_units(
            hw_graph=self.hw_graph,
            method=method,
            resolution=resolution,
            min_size=min_size,
            max_size=max_size,
            **kwargs
        )

    def allocate(
        self,
        circuit: QuantumCircuit,
        program_id: Optional[str] = None,
        priority: int = 0,
        noise_sensitive: bool = False,
        min_connectivity: float = 0.5,
        strategy: str = 'best_fit'
    ) -> Optional[AllocationResult]:
        """
        Allocate a QVM region for a circuit.

        Args:
            circuit: Quantum circuit to allocate for
            program_id: Unique identifier (auto-generated if None)
            priority: Allocation priority (higher = allocated first)
            noise_sensitive: Whether to prefer low-error regions
            min_connectivity: Minimum required edge density
            strategy: Allocation strategy ('best_fit', 'first_fit', 'smallest_fit')

        Returns:
            AllocationResult if successful, None otherwise
        """
        # Auto-generate program ID if not provided
        if program_id is None:
            program_id = f"prog_{len(self.allocation_state.allocations)}"

        # Create request
        request = LogicalQVMRequest(
            program_id=program_id,
            circuit=circuit,
            priority=priority,
            noise_sensitive=noise_sensitive,
            min_connectivity=min_connectivity
        )

        # Allocate
        return self.allocator.allocate(request, strategy=strategy)

    def allocate_batch(
        self,
        circuits: List[QuantumCircuit],
        program_ids: Optional[List[str]] = None,
        priority_sort: bool = True,
        **kwargs
    ) -> List[AllocationResult]:
        """
        Allocate multiple circuits in batch.

        Args:
            circuits: List of quantum circuits
            program_ids: List of program IDs (auto-generated if None)
            priority_sort: Whether to sort by priority
            **kwargs: Additional arguments for allocation

        Returns:
            List of successful allocations
        """
        # Create requests
        if program_ids is None:
            program_ids = [f"prog_{i}" for i in range(len(circuits))]

        requests = [
            LogicalQVMRequest(
                program_id=prog_id,
                circuit=circuit,
                **kwargs
            )
            for prog_id, circuit in zip(program_ids, circuits)
        ]

        # Allocate batch
        return self.allocator.allocate_batch(requests, priority_sort=priority_sort)

    def deallocate(self, program_id: str) -> bool:
        """
        Deallocate a program and free its qubits.

        Args:
            program_id: ID of program to deallocate

        Returns:
            True if successful, False if not found
        """
        return self.allocator.deallocate(program_id)

    def deallocate_all(self):
        """Deallocate all programs and reset state."""
        self.allocator.deallocate_all()

    def run(
        self,
        circuits: List[QuantumCircuit],
        allocations: Optional[List[AllocationResult]] = None,
        shots: int = 1024,
        auto_deallocate: bool = True,
        **kwargs
    ):
        """
        Execute circuits on the backend.

        Args:
            circuits: List of circuits to execute
            allocations: Pre-computed allocations (allocate if None)
            shots: Number of measurement shots
            auto_deallocate: Whether to deallocate after execution
            **kwargs: Additional runner arguments

        Returns:
            DynQJob for retrieving results
        """
        # Allocate if not provided
        if allocations is None:
            allocations = self.allocate_batch(circuits)

            if len(allocations) != len(circuits):
                raise RuntimeError(
                    f"Could only allocate {len(allocations)}/{len(circuits)} circuits"
                )

        # Execute
        job = self.runner.run_combined(
            circuits, allocations, shots=shots, **kwargs
        )

        # Auto-deallocate if requested
        if auto_deallocate:
            for allocation in allocations:
                self.deallocate(allocation.program_id)

        return job

    def schedule_and_run(
        self,
        circuits: List[QuantumCircuit],
        program_ids: Optional[List[str]] = None,
        shots: int = 1024,
        max_batch_size: Optional[int] = None,
        **kwargs
    ) -> List:
        """
        Schedule and execute circuits with automatic batching.

        Args:
            circuits: List of circuits to execute
            program_ids: Optional program IDs
            shots: Number of measurement shots
            max_batch_size: Maximum circuits per batch (None = all)
            **kwargs: Additional arguments

        Returns:
            List of job objects (one per batch)
        """
        jobs = []

        # Determine batch size
        if max_batch_size is None:
            max_batch_size = len(circuits)

        # Process in batches
        for i in range(0, len(circuits), max_batch_size):
            batch_circuits = circuits[i:i + max_batch_size]
            batch_ids = None
            if program_ids:
                batch_ids = program_ids[i:i + max_batch_size]

            # Allocate and run batch
            allocations = self.allocate_batch(batch_circuits, batch_ids, **kwargs)

            if allocations:
                job = self.runner.run_combined(
                    batch_circuits[:len(allocations)],
                    allocations,
                    shots=shots
                )
                jobs.append(job)

                # Deallocate
                for allocation in allocations:
                    self.deallocate(allocation.program_id)

        return jobs

    def get_stats(self) -> Dict[str, Any]:
        """
        Get hypervisor statistics.

        Returns:
            Dictionary with stats about hardware, atomic units, allocations
        """
        return {
            'hardware': {
                'name': self.backend.name,
                'num_qubits': self.hw_graph.num_qubits,
                'num_couplers': self.hw_graph.num_couplers,
                'avg_gate_error': self.hw_graph.avg_gate_error(),
                'avg_readout_error': self.hw_graph.avg_readout_error(),
            },
            'atomic_units': {
                'total': len(self.atomic_units),
                'available': len([
                    u for u in self.atomic_units
                    if self.allocation_state.is_available(u.qubits)
                ]),
                'sizes': [u.size for u in self.atomic_units],
                'avg_score': sum(u.score for u in self.atomic_units) / len(self.atomic_units)
                             if self.atomic_units else 0.0,
            },
            'allocation': self.allocation_state.get_stats(),
            'capacity': self.allocator.get_available_capacity(),
        }

    def save_atomic_units(self, filepath: str):
        """
        Save discovered atomic units to file.

        Args:
            filepath: Path to save to (JSON format)
        """
        import json

        data = {
            'backend_name': self.backend.name,
            'num_qubits': self.hw_graph.num_qubits,
            'atomic_units': [unit.to_dict() for unit in self.atomic_units]
        }

        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load_atomic_units(cls, backend, filepath: str) -> 'DynQHypervisor':
        """
        Load hypervisor with pre-discovered atomic units.

        Args:
            backend: Qiskit backend
            filepath: Path to atomic units JSON file

        Returns:
            DynQHypervisor instance with loaded units
        """
        import json
        from ..offline import AtomicUnit

        with open(filepath, 'r') as f:
            data = json.load(f)

        # Reconstruct atomic units
        atomic_units = [
            AtomicUnit.from_dict(unit_data)
            for unit_data in data['atomic_units']
        ]

        return cls(backend, atomic_units=atomic_units, auto_discover=False)

    def __repr__(self) -> str:
        return (f"DynQHypervisor(backend='{self.backend.name}', "
                f"atomic_units={len(self.atomic_units)}, "
                f"allocations={self.allocator.num_allocations}, "
                f"utilization={self.allocator.utilization:.2%})")
