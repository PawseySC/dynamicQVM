"""
Set packing algorithms for selecting non-overlapping atomic units.
"""

from typing import List, Set, Dict, Callable
import networkx as nx
from .atomic_unit import AtomicUnit
from .scoring import score_per_qubit


def greedy_set_packing(
    atomic_units: List[AtomicUnit],
    scoring_func: Callable[[AtomicUnit], float] = score_per_qubit,
    max_units: int = None
) -> List[AtomicUnit]:
    """
    Greedy algorithm for maximum weight set packing.

    Selects non-overlapping atomic units to maximize total score.

    Args:
        atomic_units: List of candidate AtomicUnit objects
        scoring_func: Function to score each unit (default: score per qubit)
        max_units: Maximum number of units to select (None for unlimited)

    Returns:
        List of selected non-overlapping AtomicUnit objects
    """
    # Score all units
    scored_units = [(unit, scoring_func(unit)) for unit in atomic_units]

    # Sort by score (descending)
    scored_units.sort(key=lambda x: x[1], reverse=True)

    # Greedy selection
    selected = []
    used_qubits: Set[int] = set()

    for unit, score in scored_units:
        # Check if unit overlaps with already selected units
        if not unit.qubits & used_qubits:  # No overlap
            selected.append(unit)
            used_qubits.update(unit.qubits)

            if max_units and len(selected) >= max_units:
                break

    return selected


def greedy_set_packing_with_utilization(
    atomic_units: List[AtomicUnit],
    total_qubits: int,
    min_utilization: float = 0.7
) -> List[AtomicUnit]:
    """
    Greedy set packing that aims for minimum qubit utilization.

    Args:
        atomic_units: List of candidate AtomicUnit objects
        total_qubits: Total number of qubits in the hardware
        min_utilization: Minimum fraction of qubits that should be covered

    Returns:
        List of selected AtomicUnit objects achieving target utilization
    """
    selected = greedy_set_packing(atomic_units)

    # Check utilization
    covered_qubits = sum(unit.size for unit in selected)
    utilization = covered_qubits / total_qubits

    # Could implement additional logic to improve utilization
    # For Phase 1, just return greedy result

    return selected


def build_conflict_graph(atomic_units: List[AtomicUnit]) -> nx.Graph:
    """
    Build conflict graph where edges represent overlapping atomic units.

    Args:
        atomic_units: List of AtomicUnit objects

    Returns:
        NetworkX graph where nodes are units and edges indicate conflicts
    """
    conflict_graph = nx.Graph()

    # Add all units as nodes
    for unit in atomic_units:
        conflict_graph.add_node(unit.unit_id, unit=unit)

    # Add conflict edges
    for i, unit1 in enumerate(atomic_units):
        for unit2 in atomic_units[i + 1:]:
            if unit1.overlaps_with(unit2):
                conflict_graph.add_edge(unit1.unit_id, unit2.unit_id)

    return conflict_graph


def maximum_weight_independent_set_greedy(
    conflict_graph: nx.Graph,
    scores: Dict[str, float]
) -> List[str]:
    """
    Approximate maximum weight independent set using greedy algorithm.

    An independent set has no conflicting (adjacent) nodes.
    This is equivalent to set packing.

    Args:
        conflict_graph: Graph where edges represent conflicts
        scores: Dictionary mapping node_id -> score

    Returns:
        List of node IDs in the independent set
    """
    # Greedy algorithm: iteratively pick highest score node and remove neighbors
    remaining = set(conflict_graph.nodes())
    selected = []

    while remaining:
        # Find highest score among remaining
        best_node = max(remaining, key=lambda n: scores.get(n, 0))

        # Add to selected
        selected.append(best_node)

        # Remove node and its neighbors from remaining
        neighbors = set(conflict_graph.neighbors(best_node))
        remaining -= {best_node}
        remaining -= neighbors

    return selected


def select_non_overlapping_units(
    atomic_units: List[AtomicUnit],
    method: str = 'greedy_score',
    **kwargs
) -> List[AtomicUnit]:
    """
    Select non-overlapping atomic units using specified method.

    Args:
        atomic_units: List of candidate AtomicUnit objects
        method: Selection method:
            - 'greedy_score': Greedy by unit score
            - 'greedy_per_qubit': Greedy by score per qubit
            - 'greedy_utilization': Aim for high qubit utilization
        **kwargs: Additional arguments for specific methods

    Returns:
        List of selected non-overlapping AtomicUnit objects
    """
    if not atomic_units:
        return []

    if method == 'greedy_score':
        return greedy_set_packing(
            atomic_units,
            scoring_func=lambda u: u.score,
            max_units=kwargs.get('max_units')
        )

    elif method == 'greedy_per_qubit':
        return greedy_set_packing(
            atomic_units,
            scoring_func=score_per_qubit,
            max_units=kwargs.get('max_units')
        )

    elif method == 'greedy_utilization':
        total_qubits = kwargs.get('total_qubits')
        min_utilization = kwargs.get('min_utilization', 0.7)

        if total_qubits is None:
            raise ValueError("total_qubits required for greedy_utilization method")

        return greedy_set_packing_with_utilization(
            atomic_units, total_qubits, min_utilization
        )

    else:
        raise ValueError(f"Unknown method: {method}")


def analyze_packing_quality(
    selected_units: List[AtomicUnit],
    all_qubits: Set[int]
) -> Dict[str, float]:
    """
    Analyze the quality of a set packing solution.

    Args:
        selected_units: List of selected AtomicUnit objects
        all_qubits: Set of all qubits in the hardware

    Returns:
        Dictionary with quality metrics:
            - 'coverage': Fraction of qubits covered
            - 'utilization': Same as coverage
            - 'num_units': Number of selected units
            - 'avg_unit_size': Average size of selected units
            - 'total_score': Sum of unit scores
    """
    if not selected_units:
        return {
            'coverage': 0.0,
            'utilization': 0.0,
            'num_units': 0,
            'avg_unit_size': 0.0,
            'total_score': 0.0
        }

    covered_qubits = set()
    for unit in selected_units:
        covered_qubits.update(unit.qubits)

    coverage = len(covered_qubits) / len(all_qubits) if all_qubits else 0.0

    avg_size = sum(unit.size for unit in selected_units) / len(selected_units)
    total_score = sum(unit.score for unit in selected_units)

    return {
        'coverage': coverage,
        'utilization': coverage,
        'num_units': len(selected_units),
        'avg_unit_size': avg_size,
        'total_score': total_score
    }
