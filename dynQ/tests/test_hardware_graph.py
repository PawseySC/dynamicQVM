"""
Unit tests for HardwareGraph and related utilities.
"""

import unittest
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from graph.hardware_graph import HardwareGraph, QubitProperties, CouplerProperties
from graph.subgraph_utils import (
    extract_connected_component,
    find_densest_subgraph,
    compute_subgraph_quality,
    get_diameter,
)


class TestQubitProperties(unittest.TestCase):
    """Test QubitProperties dataclass."""

    def test_creation(self):
        """Test creating QubitProperties."""
        props = QubitProperties(
            qubit_id=0,
            t1=100.0,
            t2=50.0,
            single_qubit_error=0.001,
            readout_error=0.01
        )
        self.assertEqual(props.qubit_id, 0)
        self.assertEqual(props.t1, 100.0)
        self.assertEqual(props.t2, 50.0)

    def test_quality_score(self):
        """Test quality score computation."""
        props = QubitProperties(
            qubit_id=0,
            single_qubit_error=0.001,
            readout_error=0.01
        )
        # Should be average of errors
        expected_score = (0.001 + 0.01) / 2
        self.assertAlmostEqual(props.quality_score, expected_score)

    def test_quality_score_no_data(self):
        """Test quality score with no data."""
        props = QubitProperties(qubit_id=0)
        self.assertEqual(props.quality_score, 1.0)


class TestCouplerProperties(unittest.TestCase):
    """Test CouplerProperties dataclass."""

    def test_creation(self):
        """Test creating CouplerProperties."""
        props = CouplerProperties(
            qubit_pair=(0, 1),
            gate_error=0.01,
            gate_duration=100.0,
            gate_type='ecr'
        )
        self.assertEqual(props.qubit_pair, (0, 1))
        self.assertEqual(props.gate_error, 0.01)
        self.assertEqual(props.gate_type, 'ecr')

    def test_quality_score(self):
        """Test quality score computation."""
        props = CouplerProperties(
            qubit_pair=(0, 1),
            gate_error=0.02
        )
        self.assertEqual(props.quality_score, 0.02)


class TestHardwareGraph(unittest.TestCase):
    """Test HardwareGraph class."""

    def setUp(self):
        """Create a simple test graph."""
        self.hw_graph = HardwareGraph(name="test_hw")

        # Add qubits 0-4
        for i in range(5):
            props = QubitProperties(
                qubit_id=i,
                single_qubit_error=0.001 * (i + 1),
                readout_error=0.01 * (i + 1)
            )
            self.hw_graph.add_qubit(i, props)

        # Add couplers in a line: 0-1-2-3-4
        for i in range(4):
            props = CouplerProperties(
                qubit_pair=(i, i + 1),
                gate_error=0.01 * (i + 1),
                gate_type='cx'
            )
            self.hw_graph.add_coupler(i, i + 1, props)

    def test_initialization(self):
        """Test graph initialization."""
        self.assertEqual(self.hw_graph.name, "test_hw")
        self.assertEqual(self.hw_graph.num_qubits, 5)
        self.assertEqual(self.hw_graph.num_couplers, 4)

    def test_add_qubit(self):
        """Test adding a qubit."""
        hw_graph = HardwareGraph()
        props = QubitProperties(qubit_id=10, t1=50.0)
        hw_graph.add_qubit(10, props)

        self.assertEqual(hw_graph.num_qubits, 1)
        self.assertIn(10, hw_graph.qubits)

        retrieved = hw_graph.get_qubit_properties(10)
        self.assertEqual(retrieved.t1, 50.0)

    def test_add_coupler(self):
        """Test adding a coupler."""
        hw_graph = HardwareGraph()
        hw_graph.add_coupler(0, 1)  # Auto-creates qubits

        self.assertEqual(hw_graph.num_qubits, 2)
        self.assertEqual(hw_graph.num_couplers, 1)

        props = hw_graph.get_coupler_properties(0, 1)
        self.assertIsNotNone(props)
        self.assertEqual(props.qubit_pair, (0, 1))

    def test_coupling_map(self):
        """Test getting coupling map."""
        coupling_map = self.hw_graph.coupling_map
        self.assertEqual(len(coupling_map), 4)
        self.assertIn([0, 1], coupling_map)
        self.assertIn([3, 4], coupling_map)

    def test_get_neighbors(self):
        """Test getting neighbors."""
        neighbors_1 = self.hw_graph.get_neighbors(1)
        self.assertEqual(neighbors_1, {0, 2})

        neighbors_0 = self.hw_graph.get_neighbors(0)
        self.assertEqual(neighbors_0, {1})

        neighbors_4 = self.hw_graph.get_neighbors(4)
        self.assertEqual(neighbors_4, {3})

    def test_is_connected(self):
        """Test connectivity check."""
        self.assertTrue(self.hw_graph.is_connected())

        # Disconnected subgraph
        self.assertFalse(self.hw_graph.is_connected({0, 1, 4}))

        # Connected subgraph
        self.assertTrue(self.hw_graph.is_connected({0, 1, 2}))

    def test_induced_subgraph(self):
        """Test extracting induced subgraph."""
        subgraph = self.hw_graph.induced_subgraph({1, 2, 3})

        self.assertEqual(subgraph.num_qubits, 3)
        self.assertEqual(subgraph.num_couplers, 2)  # 1-2 and 2-3
        self.assertTrue(subgraph.is_connected())

    def test_avg_gate_error(self):
        """Test average gate error computation."""
        # Errors are 0.01, 0.02, 0.03, 0.04 for edges 0-1, 1-2, 2-3, 3-4
        avg_error = self.hw_graph.avg_gate_error()
        expected = (0.01 + 0.02 + 0.03 + 0.04) / 4
        self.assertAlmostEqual(avg_error, expected)

        # Subgraph with edges 0-1 and 1-2
        avg_error_sub = self.hw_graph.avg_gate_error({0, 1, 2})
        expected_sub = (0.01 + 0.02) / 2
        self.assertAlmostEqual(avg_error_sub, expected_sub)

    def test_avg_readout_error(self):
        """Test average readout error computation."""
        # Errors are 0.01, 0.02, 0.03, 0.04, 0.05 for qubits 0-4
        avg_error = self.hw_graph.avg_readout_error()
        expected = (0.01 + 0.02 + 0.03 + 0.04 + 0.05) / 5
        self.assertAlmostEqual(avg_error, expected)

    def test_connectivity_score(self):
        """Test connectivity score (edge density)."""
        # Line graph: 4 edges, 5 nodes
        # Max edges = 5*4/2 = 10
        # Density = 4/10 = 0.4
        score = self.hw_graph.connectivity_score()
        self.assertAlmostEqual(score, 0.4)

        # Triangle subgraph (fully connected 3 nodes)
        hw_graph = HardwareGraph()
        hw_graph.add_coupler(0, 1)
        hw_graph.add_coupler(1, 2)
        hw_graph.add_coupler(0, 2)
        score = hw_graph.connectivity_score()
        self.assertAlmostEqual(score, 1.0)  # Fully connected

    def test_to_from_config(self):
        """Test serialization to/from config dictionary."""
        config = self.hw_graph.to_config()

        self.assertEqual(config['name'], 'test_hw')
        self.assertEqual(len(config['qubits']), 5)
        self.assertEqual(len(config['couplers']), 4)

        # Reconstruct from config
        hw_graph_reconstructed = HardwareGraph.from_config(config)

        self.assertEqual(hw_graph_reconstructed.num_qubits, 5)
        self.assertEqual(hw_graph_reconstructed.num_couplers, 4)
        self.assertEqual(hw_graph_reconstructed.name, 'test_hw')


class TestSubgraphUtils(unittest.TestCase):
    """Test subgraph utility functions."""

    def setUp(self):
        """Create a test graph with more complex topology."""
        # Create a small grid: 3x3 grid
        #   0 - 1 - 2
        #   |   |   |
        #   3 - 4 - 5
        #   |   |   |
        #   6 - 7 - 8

        self.hw_graph = HardwareGraph(name="grid_3x3")

        # Add qubits
        for i in range(9):
            props = QubitProperties(
                qubit_id=i,
                single_qubit_error=0.001,
                readout_error=0.01
            )
            self.hw_graph.add_qubit(i, props)

        # Add horizontal edges
        for row in range(3):
            for col in range(2):
                q1 = row * 3 + col
                q2 = row * 3 + col + 1
                self.hw_graph.add_coupler(q1, q2)

        # Add vertical edges
        for row in range(2):
            for col in range(3):
                q1 = row * 3 + col
                q2 = (row + 1) * 3 + col
                self.hw_graph.add_coupler(q1, q2)

    def test_extract_connected_component(self):
        """Test extracting connected component."""
        component = extract_connected_component(self.hw_graph, seed_qubit=0)
        self.assertEqual(len(component), 9)  # All connected

        # With max size
        component = extract_connected_component(self.hw_graph, seed_qubit=4, max_size=5)
        self.assertLessEqual(len(component), 5)
        self.assertIn(4, component)

    def test_find_densest_subgraph(self):
        """Test finding dense subgraph."""
        # Find subgraph of size 4 starting from center
        subgraph = find_densest_subgraph(self.hw_graph, target_size=4, seed_qubit=4)

        self.assertEqual(len(subgraph), 4)
        self.assertIn(4, subgraph)  # Seed should be included

    def test_compute_subgraph_quality(self):
        """Test quality score computation."""
        # Center cross: {1, 3, 4, 5, 7} should be high quality
        center_cross = {1, 3, 4, 5, 7}
        quality = compute_subgraph_quality(self.hw_graph, center_cross)

        self.assertGreater(quality, 0.0)
        self.assertLessEqual(quality, 1.0)

    def test_get_diameter(self):
        """Test diameter computation."""
        # Full 3x3 grid diameter should be 4 (corner to corner)
        diameter = get_diameter(self.hw_graph)
        self.assertEqual(diameter, 4)

        # Line graph 0-1-2 diameter should be 2
        line_diameter = get_diameter(self.hw_graph, {0, 1, 2})
        self.assertEqual(line_diameter, 2)


def create_realistic_backend_graph():
    """
    Create a more realistic backend graph for integration testing.
    Simulates a small portion of an IBM backend.
    """
    hw_graph = HardwareGraph(name="realistic_test", directed=False)

    # Create a 7-qubit star topology (like IBM's basic unit)
    #     0
    #     |
    # 2 - 1 - 3 - 5
    #     |       |
    #     4       6

    for i in range(7):
        props = QubitProperties(
            qubit_id=i,
            t1=80.0 + i * 5,  # Varying T1
            t2=40.0 + i * 2,  # Varying T2
            single_qubit_error=0.0005 + i * 0.0001,
            readout_error=0.01 + i * 0.001
        )
        hw_graph.add_qubit(i, props)

    # Add couplers
    edges = [(1, 0), (1, 2), (1, 3), (1, 4), (3, 5), (5, 6)]
    for i, (q1, q2) in enumerate(edges):
        props = CouplerProperties(
            qubit_pair=(q1, q2),
            gate_error=0.008 + i * 0.001,
            gate_duration=200.0 + i * 10,
            gate_type='ecr'
        )
        hw_graph.add_coupler(q1, q2, props)

    return hw_graph


class TestRealisticGraph(unittest.TestCase):
    """Test with a realistic backend graph."""

    def setUp(self):
        """Create realistic backend graph."""
        self.hw_graph = create_realistic_backend_graph()

    def test_realistic_graph_properties(self):
        """Test properties of realistic graph."""
        self.assertEqual(self.hw_graph.num_qubits, 7)
        self.assertEqual(self.hw_graph.num_couplers, 6)
        self.assertTrue(self.hw_graph.is_connected())

    def test_find_best_subgraph_in_realistic(self):
        """Test finding best subgraph in realistic topology."""
        # Find a 3-qubit subgraph
        subgraph = find_densest_subgraph(self.hw_graph, target_size=3, seed_qubit=1)

        self.assertEqual(len(subgraph), 3)
        self.assertTrue(self.hw_graph.is_connected(subgraph))

    def test_quality_metrics(self):
        """Test quality metrics on realistic graph."""
        avg_gate_error = self.hw_graph.avg_gate_error()
        avg_readout_error = self.hw_graph.avg_readout_error()

        self.assertGreater(avg_gate_error, 0.0)
        self.assertLess(avg_gate_error, 1.0)
        self.assertGreater(avg_readout_error, 0.0)
        self.assertLess(avg_readout_error, 1.0)


if __name__ == '__main__':
    unittest.main()
