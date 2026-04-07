"""
End-to-end integration tests for dynQ system.
"""

import unittest
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from qiskit.providers.fake_provider import GenericBackendV2

from dynQ import DynQHypervisor
from dynQ.graph import HardwareGraph, QubitProperties, CouplerProperties
from dynQ.compiler import CircuitCombiner


def create_test_backend(num_qubits=20):
    """Create a fake backend for testing."""
    # Create a simple coupling map (linear chain)
    coupling_map = [[i, i+1] for i in range(num_qubits-1)]
    # Add reverse direction
    coupling_map += [[i+1, i] for i in range(num_qubits-1)]

    backend = GenericBackendV2(
        num_qubits=num_qubits,
        coupling_map=coupling_map,
        basis_gates=['cx', 'id', 'rz', 'sx', 'x'],
        control_flow=True
    )

    return backend


def create_simple_circuit(num_qubits=3):
    """Create a simple test circuit."""
    qc = QuantumCircuit(num_qubits, num_qubits)

    # Add some gates
    qc.h(0)
    if num_qubits > 1:
        qc.cx(0, 1)
    if num_qubits > 2:
        qc.cx(1, 2)

    # Measure all
    qc.measure(range(num_qubits), range(num_qubits))

    return qc


class TestDynQIntegration(unittest.TestCase):
    """Integration tests for complete dynQ pipeline."""

    def setUp(self):
        """Create test backend and hypervisor."""
        self.backend = create_test_backend(num_qubits=20)
        self.hypervisor = DynQHypervisor(
            self.backend,
            auto_discover=True,
            discovery_params={
                'method': 'louvain',
                'min_size': 3,
                'max_size': 10,
                'resolution': 1.0
            }
        )

    def test_hardware_graph_creation(self):
        """Test that hardware graph is created from backend."""
        hw_graph = self.hypervisor.hw_graph

        self.assertEqual(hw_graph.num_qubits, 20)
        self.assertGreater(hw_graph.num_couplers, 0)
        self.assertTrue(hw_graph.is_connected())

    def test_atomic_unit_discovery(self):
        """Test that atomic units are discovered."""
        atomic_units = self.hypervisor.atomic_units

        # Should discover at least one atomic unit
        self.assertGreater(len(atomic_units), 0)

        # All units should meet size constraints
        for unit in atomic_units:
            self.assertGreaterEqual(unit.size, 3)
            self.assertLessEqual(unit.size, 10)
            self.assertGreater(unit.score, 0.0)

    def test_single_circuit_allocation(self):
        """Test allocating a single circuit."""
        circuit = create_simple_circuit(3)

        allocation = self.hypervisor.allocate(
            circuit,
            program_id='test_prog',
            strategy='best_fit'
        )

        # Should successfully allocate
        self.assertIsNotNone(allocation)
        self.assertEqual(allocation.program_id, 'test_prog')
        self.assertGreaterEqual(len(allocation.physical_qubits), 3)

        # Qubits should be from hardware
        self.assertTrue(allocation.physical_qubits.issubset(
            self.hypervisor.hw_graph.qubits
        ))

    def test_batch_allocation(self):
        """Test allocating multiple circuits in batch."""
        circuits = [
            create_simple_circuit(3),
            create_simple_circuit(4),
            create_simple_circuit(3),
        ]

        allocations = self.hypervisor.allocate_batch(circuits)

        # Should allocate at least some circuits
        self.assertGreater(len(allocations), 0)

        # Check non-overlapping
        all_qubits = set()
        for allocation in allocations:
            # No overlap
            self.assertFalse(allocation.physical_qubits & all_qubits)
            all_qubits.update(allocation.physical_qubits)

    def test_deallocation(self):
        """Test deallocating circuits."""
        circuit = create_simple_circuit(3)

        # Allocate
        allocation = self.hypervisor.allocate(circuit, program_id='test')
        self.assertIsNotNone(allocation)

        # Check utilization increased
        self.assertGreater(self.hypervisor.allocator.utilization, 0)

        # Deallocate
        success = self.hypervisor.deallocate('test')
        self.assertTrue(success)

        # Check utilization decreased
        self.assertEqual(self.hypervisor.allocator.utilization, 0)

    def test_circuit_combining(self):
        """Test combining multiple circuits."""
        circuits = [
            create_simple_circuit(3),
            create_simple_circuit(2),
        ]

        # Allocate
        allocations = self.hypervisor.allocate_batch(circuits)

        # Should allocate at least one circuit
        self.assertGreaterEqual(len(allocations), 1)

        # Combine allocated circuits (use only successfully allocated ones)
        allocated_circuits = circuits[:len(allocations)]
        combiner = CircuitCombiner(self.backend.num_qubits)
        combined_circuit, clbit_counts = combiner.combine_circuits(
            allocated_circuits, allocations
        )

        # Check combined circuit
        self.assertIsNotNone(combined_circuit)
        self.assertEqual(combined_circuit.num_qubits, self.backend.num_qubits)

        # Check classical bits
        self.assertEqual(len(clbit_counts), len(allocations))
        for i, circuit in enumerate(allocated_circuits):
            self.assertEqual(clbit_counts[i], circuit.num_clbits)

    def test_stats(self):
        """Test getting hypervisor statistics."""
        stats = self.hypervisor.get_stats()

        # Check structure
        self.assertIn('hardware', stats)
        self.assertIn('atomic_units', stats)
        self.assertIn('allocation', stats)
        self.assertIn('capacity', stats)

        # Check values
        self.assertEqual(stats['hardware']['num_qubits'], 20)
        self.assertGreater(stats['atomic_units']['total'], 0)

    def test_save_load_atomic_units(self):
        """Test saving and loading atomic units."""
        import tempfile
        import os

        # Save atomic units
        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.json') as f:
            filepath = f.name

        try:
            self.hypervisor.save_atomic_units(filepath)

            # Load into new hypervisor
            hypervisor2 = DynQHypervisor.load_atomic_units(self.backend, filepath)

            # Check atomic units match
            self.assertEqual(
                len(hypervisor2.atomic_units),
                len(self.hypervisor.atomic_units)
            )

        finally:
            # Cleanup
            if os.path.exists(filepath):
                os.remove(filepath)


class TestCircuitCombiner(unittest.TestCase):
    """Test circuit combiner functionality."""

    def test_result_demultiplexing(self):
        """Test demultiplexing combined results."""
        combiner = CircuitCombiner(num_physical_qubits=10)

        # Simulate combined measurement results
        # Circuit 1: 2 clbits, Circuit 2: 3 clbits
        # Combined: 5 clbits total
        combined_counts = {
            '100 01': 500,  # Circuit 1 (3 bits): 100, Circuit 0 (2 bits): 01
            '101 11': 300,  # Circuit 1 (3 bits): 101, Circuit 0 (2 bits): 11
            '110 00': 200,  # Circuit 1 (3 bits): 110, Circuit 0 (2 bits): 00
        }

        clbit_counts = [2, 3]

        # Demultiplex
        individual_counts = combiner.demultiplex_results(
            combined_counts, clbit_counts, remove_spaces=True
        )

        # Check results
        self.assertEqual(len(individual_counts), 2)

        # Circuit 1 should have counts for '01', '11', '00'
        self.assertEqual(individual_counts[0]['01'], 500)
        self.assertEqual(individual_counts[0]['11'], 300)
        self.assertEqual(individual_counts[0]['00'], 200)

        # Circuit 2 should have counts for '100', '101', '110'
        self.assertEqual(individual_counts[1]['100'], 500)
        self.assertEqual(individual_counts[1]['101'], 300)
        self.assertEqual(individual_counts[1]['110'], 200)


if __name__ == '__main__':
    unittest.main(verbosity=2)
