"""Circuit combiner for merging multiple circuits onto physical hardware."""

from typing import List, Dict, Set, Tuple
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit.library import Reset

from ..api.qvm_request import AllocationResult


class CircuitCombiner:
    """
    Combines multiple quantum circuits onto a shared physical backend.

    Each circuit is mapped to a non-overlapping region of physical qubits.
    """

    def __init__(self, num_physical_qubits: int):
        """
        Initialize circuit combiner.

        Args:
            num_physical_qubits: Total number of physical qubits in the backend
        """
        self.num_physical_qubits = num_physical_qubits

    def combine_circuits(
        self,
        circuits: List[QuantumCircuit],
        allocations: List[AllocationResult],
        add_barriers: bool = True,
        add_resets: bool = False
    ) -> Tuple[QuantumCircuit, List[int]]:
        """
        Combine multiple circuits into a single circuit for the backend.

        Args:
            circuits: List of QuantumCircuit objects to combine
            allocations: List of AllocationResult objects (one per circuit)
            add_barriers: Whether to add barriers between regions
            add_resets: Whether to add reset gates (for time-multiplexing)

        Returns:
            Tuple of (combined_circuit, clbit_counts)
            where clbit_counts is list of classical bit counts per circuit
        """
        if len(circuits) != len(allocations):
            raise ValueError("Number of circuits must match number of allocations")

        # Create combined circuit with all physical qubits
        qreg = QuantumRegister(self.num_physical_qubits, 'q')
        combined = QuantumCircuit(qreg)

        # Track classical bit counts for demultiplexing
        clbit_counts = []

        # Add each circuit to the combined circuit
        for circuit, allocation in zip(circuits, allocations):
            # Get physical qubit mapping
            physical_qubits = sorted(list(allocation.physical_qubits))

            if len(physical_qubits) < circuit.num_qubits:
                raise ValueError(
                    f"Allocation has {len(physical_qubits)} qubits but "
                    f"circuit needs {circuit.num_qubits}"
                )

            # Create logical-to-physical mapping
            # Circuit qubit i -> physical qubit physical_qubits[i]
            qubit_map = {
                circuit.qubits[i]: qreg[physical_qubits[i]]
                for i in range(circuit.num_qubits)
            }

            # Add classical register with unique name
            creg_name = f"creg_{allocation.program_id}"
            creg = ClassicalRegister(circuit.num_clbits, creg_name)
            combined.add_register(creg)
            clbit_counts.append(circuit.num_clbits)

            # Map classical bits
            clbit_map = {
                circuit.clbits[i]: creg[i]
                for i in range(circuit.num_clbits)
            }

            # Optional: Add barrier before this circuit
            if add_barriers and combined.depth() > 0:
                combined.barrier(physical_qubits)

            # Optional: Add reset gates (for time-multiplexing)
            if add_resets:
                for phys_q in physical_qubits:
                    combined.reset(qreg[phys_q])

            # Add circuit instructions with remapped qubits/clbits
            for instruction in circuit.data:
                # Map qubits
                mapped_qubits = [qubit_map[q] for q in instruction.qubits]

                # Map classical bits (if any)
                mapped_clbits = [clbit_map[c] for c in instruction.clbits]

                # Add instruction to combined circuit
                combined.append(
                    instruction.operation,
                    qargs=mapped_qubits,
                    cargs=mapped_clbits
                )

        return combined, clbit_counts

    def demultiplex_results(
        self,
        combined_counts: Dict[str, int],
        clbit_counts: List[int],
        remove_spaces: bool = True
    ) -> List[Dict[str, int]]:
        """
        Demultiplex combined measurement results into individual circuit results.

        Args:
            combined_counts: Measurement counts from combined circuit
            clbit_counts: List of classical bit counts per circuit
            remove_spaces: Whether to remove spaces from measurement strings

        Returns:
            List of measurement count dicts, one per circuit
        """
        num_circuits = len(clbit_counts)
        individual_counts = [
            {} for _ in range(num_circuits)
        ]

        for bitstring, count in combined_counts.items():
            # Remove spaces if requested
            if remove_spaces:
                bitstring = bitstring.replace(' ', '')

            # Split bitstring from right to left by clbit counts
            # Qiskit order: [Circuit N] ... [Circuit 1] [Circuit 0]
            # Circuit 0 is at the rightmost (end) of the string.
            pos = len(bitstring)
            for i in range(num_circuits):
                # Extract this circuit's measurement (from right)
                clbits = clbit_counts[i]
                start_pos = pos - clbits
                circuit_bits = bitstring[start_pos:pos]

                # Add to individual counts
                if circuit_bits not in individual_counts[i]:
                    individual_counts[i][circuit_bits] = 0
                individual_counts[i][circuit_bits] += count

                pos = start_pos

        return individual_counts


class MappingGenerator:
    """
    Generates qubit mappings for circuit transpilation.

    Maps logical circuit qubits to physical hardware qubits.
    """

    @staticmethod
    def create_initial_layout(
        circuit: QuantumCircuit,
        allocation: AllocationResult
    ) -> Dict:
        """
        Create initial layout mapping for Qiskit transpiler.

        Args:
            circuit: Quantum circuit to map
            allocation: Allocation result with physical qubits

        Returns:
            Dictionary mapping Qubit objects -> physical qubit ID
        """
        physical_qubits = sorted(list(allocation.physical_qubits))

        if len(physical_qubits) < circuit.num_qubits:
            raise ValueError(
                f"Allocation has {len(physical_qubits)} qubits but "
                f"circuit needs {circuit.num_qubits}"
            )

        # Map circuit Qubit objects to physical qubit indices
        # This is the correct format for Qiskit transpiler
        return {
            circuit.qubits[i]: physical_qubits[i]
            for i in range(circuit.num_qubits)
        }

    @staticmethod
    def create_coupling_map(allocation: AllocationResult) -> List[List[int]]:
        """
        Create coupling map for the allocated region.

        Args:
            allocation: Allocation result with hw_graph

        Returns:
            Coupling map in Qiskit format [[q1, q2], ...]
        """
        if allocation.hw_graph is None:
            # No hardware graph available, return empty coupling map
            return []

        return allocation.hw_graph.coupling_map


def combine_circuits_from_allocations(
    circuits: List[QuantumCircuit],
    allocations: List[AllocationResult],
    num_physical_qubits: int,
    **kwargs
) -> Tuple[QuantumCircuit, List[int]]:
    """
    Convenience function to combine circuits using allocations.

    Args:
        circuits: List of circuits to combine
        allocations: List of allocation results
        num_physical_qubits: Total physical qubits in backend
        **kwargs: Additional arguments for CircuitCombiner.combine_circuits()

    Returns:
        Tuple of (combined_circuit, clbit_counts)
    """
    combiner = CircuitCombiner(num_physical_qubits)
    return combiner.combine_circuits(circuits, allocations, **kwargs)
