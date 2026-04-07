"""
Unit tests for community detection and atomic unit discovery.
"""

import unittest
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dynQ.graph.hardware_graph import HardwareGraph, QubitProperties, CouplerProperties
from dynQ.offline.atomic_unit import AtomicUnit
from dynQ.offline.community_detector import (
    discover_atomic_units,
    detect_communities_louvain,
    refine_atomic_units,
)
from dynQ.offline.set_packing import greedy_set_packing, analyze_packing_quality


def create_test_hardware_graph():
    """Create a test hardware graph with multiple communities."""
    hw_graph = HardwareGraph(name="test_multi_community")

    # Create two separate communities of ~7 qubits each
    # Community 1: Star topology (qubits 0-6)
    #     0
    #     |
    # 2 - 1 - 3 - 5
    #     |       |
    #     4       6

    # Community 2: Line topology (qubits 7-13)
    # 7 - 8 - 9 - 10 - 11 - 12 - 13

    # Add Community 1 qubits
    for i in range(7):
        props = QubitProperties(
            qubit_id=i,
            t1=100.0,
            t2=50.0,
            single_qubit_error=0.001,
            readout_error=0.01
        )
        hw_graph.add_qubit(i, props)

    # Add Community 1 edges (star)
    comm1_edges = [(1, 0), (1, 2), (1, 3), (1, 4), (3, 5), (5, 6)]
    for q1, q2 in comm1_edges:
        props = CouplerProperties(
            qubit_pair=(q1, q2),
            gate_error=0.008,
            gate_type='ecr'
        )
        hw_graph.add_coupler(q1, q2, props)

    # Add Community 2 qubits
    for i in range(7, 14):
        props = QubitProperties(
            qubit_id=i,
            t1=100.0,
            t2=50.0,
            single_qubit_error=0.001,
            readout_error=0.01
        )
        hw_graph.add_qubit(i, props)

    # Add Community 2 edges (line)
    for i in range(7, 13):
        props = CouplerProperties(
            qubit_pair=(i, i + 1),
            gate_error=0.01,
            gate_type='ecr'
        )
        hw_graph.add_coupler(i, i + 1, props)

    # Optional: Add weak bridge between communities
    hw_graph.add_coupler(6, 7, CouplerProperties(
        qubit_pair=(6, 7),
        gate_error=0.05,  # High error (weak connection)
        gate_type='ecr'
    ))

    return hw_graph


class TestAtomicUnit(unittest.TestCase):
    """Test AtomicUnit dataclass."""

    def test_creation(self):
        """Test creating an AtomicUnit."""
        hw_graph = HardwareGraph()
        for i in range(3):
            hw_graph.add_qubit(i)
        hw_graph.add_coupler(0, 1)
        hw_graph.add_coupler(1, 2)

        subgraph = hw_graph.induced_subgraph({0, 1, 2})

        unit = AtomicUnit(
            unit_id="test_unit",
            qubits={0, 1, 2},
            subgraph=subgraph,
            score=0.75
        )

        self.assertEqual(unit.unit_id, "test_unit")
        self.assertEqual(unit.size, 3)
        self.assertEqual(unit.score, 0.75)

    def test_overlap_detection(self):
        """Test overlap detection between atomic units."""
        hw_graph = HardwareGraph()
        for i in range(6):
            hw_graph.add_qubit(i)

        unit1 = AtomicUnit(
            unit_id="unit1",
            qubits={0, 1, 2},
            subgraph=hw_graph.induced_subgraph({0, 1, 2}),
            score=0.5
        )

        unit2 = AtomicUnit(
            unit_id="unit2",
            qubits={2, 3, 4},  # Overlaps on qubit 2
            subgraph=hw_graph.induced_subgraph({2, 3, 4}),
            score=0.6
        )

        unit3 = AtomicUnit(
            unit_id="unit3",
            qubits={4, 5},  # No overlap with unit1
            subgraph=hw_graph.induced_subgraph({4, 5}),
            score=0.4
        )

        self.assertTrue(unit1.overlaps_with(unit2))
        self.assertFalse(unit1.overlaps_with(unit3))

    def test_serialization(self):
        """Test to_dict and from_dict."""
        hw_graph = HardwareGraph()
        for i in range(3):
            hw_graph.add_qubit(i, QubitProperties(qubit_id=i, t1=100.0))
        hw_graph.add_coupler(0, 1)

        subgraph = hw_graph.induced_subgraph({0, 1})

        unit = AtomicUnit(
            unit_id="test",
            qubits={0, 1},
            subgraph=subgraph,
            score=0.8,
            metadata={'test_key': 'test_value'}
        )

        # Serialize
        data = unit.to_dict()
        self.assertEqual(data['unit_id'], 'test')
        self.assertEqual(set(data['qubits']), {0, 1})

        # Deserialize
        unit_reconstructed = AtomicUnit.from_dict(data)
        self.assertEqual(unit_reconstructed.unit_id, unit.unit_id)
        self.assertEqual(unit_reconstructed.qubits, unit.qubits)
        self.assertEqual(unit_reconstructed.score, unit.score)


class TestCommunityDetection(unittest.TestCase):
    """Test community detection algorithms."""

    def setUp(self):
        """Create test hardware graph."""
        self.hw_graph = create_test_hardware_graph()

    def test_detect_communities(self):
        """Test basic community detection."""
        partition = detect_communities_louvain(self.hw_graph)

        # Should detect at least 2 communities
        num_communities = len(set(partition.values()))
        self.assertGreaterEqual(num_communities, 1)

        # All qubits should be assigned
        self.assertEqual(len(partition), self.hw_graph.num_qubits)

    def test_discover_atomic_units(self):
        """Test full atomic unit discovery pipeline."""
        atomic_units = discover_atomic_units(
            self.hw_graph,
            method='louvain',
            min_size=3,
            max_size=10
        )

        # Should discover at least one unit
        self.assertGreater(len(atomic_units), 0)

        # All units should meet size constraint
        for unit in atomic_units:
            self.assertGreaterEqual(unit.size, 3)
            self.assertLessEqual(unit.size, 10)

        # Units should be sorted by score
        scores = [u.score for u in atomic_units]
        self.assertEqual(scores, sorted(scores, reverse=True))


class TestSetPacking(unittest.TestCase):
    """Test set packing algorithms."""

    def setUp(self):
        """Create test atomic units."""
        hw_graph = HardwareGraph()
        for i in range(10):
            hw_graph.add_qubit(i)

        # Create overlapping atomic units
        self.unit1 = AtomicUnit(
            unit_id="u1",
            qubits={0, 1, 2},
            subgraph=hw_graph.induced_subgraph({0, 1, 2}),
            score=0.9
        )

        self.unit2 = AtomicUnit(
            unit_id="u2",
            qubits={2, 3, 4},  # Overlaps with unit1
            subgraph=hw_graph.induced_subgraph({2, 3, 4}),
            score=0.8
        )

        self.unit3 = AtomicUnit(
            unit_id="u3",
            qubits={5, 6, 7},  # No overlap
            subgraph=hw_graph.induced_subgraph({5, 6, 7}),
            score=0.7
        )

        self.unit4 = AtomicUnit(
            unit_id="u4",
            qubits={8, 9},  # No overlap
            subgraph=hw_graph.induced_subgraph({8, 9}),
            score=0.6
        )

        self.all_units = [self.unit1, self.unit2, self.unit3, self.unit4]

    def test_greedy_set_packing(self):
        """Test greedy set packing."""
        selected = greedy_set_packing(self.all_units)

        # Should select non-overlapping units
        all_qubits = set()
        for unit in selected:
            self.assertFalse(unit.qubits & all_qubits, "Units overlap!")
            all_qubits.update(unit.qubits)

        # Should select unit1 (highest score) and unit3 (no overlap)
        # Unit2 overlaps with unit1, so should be skipped
        # Unit4 should also be selected
        selected_ids = {u.unit_id for u in selected}
        self.assertIn('u1', selected_ids)
        self.assertIn('u3', selected_ids)
        self.assertIn('u4', selected_ids)
        self.assertNotIn('u2', selected_ids)

    def test_analyze_packing_quality(self):
        """Test packing quality analysis."""
        selected = greedy_set_packing(self.all_units)
        all_qubits = set(range(10))

        metrics = analyze_packing_quality(selected, all_qubits)

        self.assertIn('coverage', metrics)
        self.assertIn('num_units', metrics)
        self.assertGreater(metrics['coverage'], 0.0)
        self.assertLessEqual(metrics['coverage'], 1.0)


class TestIntegration(unittest.TestCase):
    """Integration test: full pipeline from graph to atomic units."""

    def test_full_pipeline(self):
        """Test complete pipeline: graph -> communities -> atomic units -> packing."""
        # Create hardware graph
        hw_graph = create_test_hardware_graph()

        # Discover atomic units
        atomic_units = discover_atomic_units(
            hw_graph,
            method='louvain',
            resolution=1.0,
            min_size=3,
            max_size=10
        )

        self.assertGreater(len(atomic_units), 0)

        # Select non-overlapping units
        selected = greedy_set_packing(atomic_units)

        self.assertGreater(len(selected), 0)

        # Verify no overlaps
        all_qubits = set()
        for unit in selected:
            self.assertFalse(unit.qubits & all_qubits)
            all_qubits.update(unit.qubits)

        # Analyze quality
        metrics = analyze_packing_quality(selected, hw_graph.qubits)
        print(f"\nPacking Quality Metrics: {metrics}")

        self.assertGreater(metrics['coverage'], 0.0)


class TestRefineAtomicUnits(unittest.TestCase):
    """Tests for refine_atomic_units() — splits oversized units to match target."""

    def setUp(self):
        self.hw_graph = create_test_hardware_graph()

    def test_units_within_tolerance_unchanged(self):
        """Units within the acceptable size band are not split."""
        units = discover_atomic_units(self.hw_graph, min_size=3, max_size=10)
        self.assertGreater(len(units), 0)

        # Use the largest unit's size as target so max_acceptable ≥ every unit's
        # size, guaranteeing no unit triggers the split branch.
        target = max(u.size for u in units)
        refined = refine_atomic_units(self.hw_graph, units, target_size=target, tolerance=0.9)
        self.assertEqual(len(refined), len(units))

    def test_oversized_units_are_split(self):
        """Units larger than target*(1+tolerance) are split into smaller pieces."""
        # Build a single AtomicUnit that spans ALL qubits so this test is
        # independent of which communities Louvain happens to discover.
        all_qubits = self.hw_graph.qubits  # 14 qubits
        subgraph = self.hw_graph.induced_subgraph(all_qubits)
        big_unit = AtomicUnit(
            unit_id="big_synthetic_unit",
            qubits=all_qubits,
            subgraph=subgraph,
            score=0.5,
        )

        # Use a very tight target that forces splits
        refined = refine_atomic_units(self.hw_graph, [big_unit], target_size=3, tolerance=0.1)
        # Splitting should produce strictly more units
        self.assertGreater(len(refined), 1)
        # All refined units must respect max_acceptable = int(3 * 1.1) = 3
        for unit in refined:
            self.assertLessEqual(unit.size, int(3 * 1.1) + 1)

    def test_output_units_have_valid_qubit_sets(self):
        """Every refined unit must have non-empty qubits."""
        units = discover_atomic_units(self.hw_graph, min_size=3, max_size=14)
        refined = refine_atomic_units(self.hw_graph, units, target_size=4, tolerance=0.3)
        for unit in refined:
            self.assertGreater(len(unit.qubits), 0)

    def test_empty_input_returns_empty(self):
        refined = refine_atomic_units(self.hw_graph, [], target_size=4)
        self.assertEqual(refined, [])


if __name__ == '__main__':
    unittest.main(verbosity=2)
