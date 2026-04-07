"""
Scoring functions for atomic units and regions.
"""

from typing import Set, Dict, Optional
import numpy as np
from ..graph.hardware_graph import HardwareGraph
from .atomic_unit import AtomicUnit


def score_atomic_unit(
    hw_graph: HardwareGraph,
    qubits: Set[int],
    weights: Optional[Dict[str, float]] = None
) -> float:
    """
    Compute a quality score for a candidate atomic unit.

    Args:
        hw_graph: Full hardware graph
        qubits: Set of qubits in the candidate unit
        weights: Optional weights for different metrics:
            - 'connectivity': Edge density (default 0.25)
            - 'gate_error': Two-qubit gate quality (default 0.35)
            - 'readout_error': Readout quality (default 0.20)
            - 'uniformity': Noise uniformity (default 0.20)

    Returns:
        Quality score (higher is better, range ~0-1)
    """
    if not qubits or len(qubits) == 0:
        return 0.0

    # Default weights
    if weights is None:
        weights = {
            'connectivity': 0.25,
            'gate_error': 0.35,
            'readout_error': 0.20,
            'uniformity': 0.20
        }

    # 1. Connectivity score (edge density)
    connectivity = hw_graph.connectivity_score(qubits)

    # 2. Gate error score (lower error = higher score)
    avg_gate_error = hw_graph.avg_gate_error(qubits)
    gate_score = max(0, 1.0 - avg_gate_error * 100)  # Assuming errors ~0.01

    # 3. Readout error score
    avg_readout_error = hw_graph.avg_readout_error(qubits)
    readout_score = max(0, 1.0 - avg_readout_error * 10)  # Assuming errors ~0.1

    # 4. Uniformity score (how similar are the qubits/couplers)
    uniformity_score = compute_uniformity(hw_graph, qubits)

    # Weighted combination
    total_score = (
        weights['connectivity'] * connectivity +
        weights['gate_error'] * gate_score +
        weights['readout_error'] * readout_score +
        weights['uniformity'] * uniformity_score
    )

    return total_score


def compute_uniformity(hw_graph: HardwareGraph, qubits: Set[int]) -> float:
    """
    Compute uniformity score for a set of qubits.

    Uniformity measures how similar the qubits and couplers are in quality.
    Lower variance in error rates = higher uniformity.

    Args:
        hw_graph: Hardware graph
        qubits: Set of qubits to analyze

    Returns:
        Uniformity score (0-1, where 1 is perfectly uniform)
    """
    if len(qubits) <= 1:
        return 1.0

    # Collect gate errors
    gate_errors = []
    subgraph = hw_graph.graph.subgraph(qubits)
    for q1, q2 in subgraph.edges():
        props = hw_graph.get_coupler_properties(q1, q2)
        if props and props.gate_error is not None:
            gate_errors.append(props.gate_error)

    # Collect readout errors
    readout_errors = []
    for q in qubits:
        props = hw_graph.get_qubit_properties(q)
        if props and props.readout_error is not None:
            readout_errors.append(props.readout_error)

    # Compute coefficient of variation (std / mean) for each
    uniformity_scores = []

    if gate_errors:
        gate_std = np.std(gate_errors)
        gate_mean = np.mean(gate_errors)
        if gate_mean > 0:
            gate_cv = gate_std / gate_mean
            # Convert CV to score (lower CV = higher score)
            uniformity_scores.append(max(0, 1.0 - gate_cv))

    if readout_errors:
        readout_std = np.std(readout_errors)
        readout_mean = np.mean(readout_errors)
        if readout_mean > 0:
            readout_cv = readout_std / readout_mean
            uniformity_scores.append(max(0, 1.0 - readout_cv))

    if not uniformity_scores:
        return 1.0  # No data, assume uniform

    return np.mean(uniformity_scores)


def score_for_size(atomic_unit: AtomicUnit, target_size: int) -> float:
    """
    Score an atomic unit based on how well it matches a target size.

    Args:
        atomic_unit: The atomic unit to score
        target_size: Desired number of qubits

    Returns:
        Size matching score (0-1, where 1 is perfect match)
    """
    size_diff = abs(atomic_unit.size - target_size)

    # Exact match
    if size_diff == 0:
        return 1.0

    # Penalize difference (exponential decay)
    # Can still use unit if it's larger than needed
    if atomic_unit.size >= target_size:
        # Prefer smaller units (less waste)
        penalty = (atomic_unit.size - target_size) / target_size
        return max(0, 1.0 - 0.2 * penalty)
    else:
        # Cannot use if too small
        return 0.0


def score_for_demand(
    atomic_unit: AtomicUnit,
    demand_graph: Optional[any] = None,  # Would be ProgramGraph type
    required_connectivity: float = 0.5
) -> float:
    """
    Score an atomic unit based on how well it matches a demand graph.

    Args:
        atomic_unit: The atomic unit to score
        demand_graph: Program's interaction graph (optional for now)
        required_connectivity: Minimum required edge density

    Returns:
        Demand matching score (0-1)
    """
    # For Phase 1, just check connectivity threshold
    if atomic_unit.connectivity < required_connectivity:
        return 0.0

    # Higher connectivity is better
    connectivity_score = min(1.0, atomic_unit.connectivity / required_connectivity)

    # Combine with base quality score
    quality_score = atomic_unit.score

    return 0.5 * connectivity_score + 0.5 * quality_score


def rank_atomic_units_for_job(
    atomic_units: list,
    required_size: int,
    available_qubits: Set[int],
    min_connectivity: float = 0.5
) -> list:
    """
    Rank atomic units by their suitability for a job.

    Args:
        atomic_units: List of AtomicUnit objects
        required_size: Number of qubits needed
        available_qubits: Qubits currently not allocated
        min_connectivity: Minimum required edge density

    Returns:
        List of (AtomicUnit, combined_score) tuples, sorted by score (descending)
    """
    candidates = []

    for unit in atomic_units:
        # Check if unit is available (no overlap with used qubits)
        if not unit.qubits.issubset(available_qubits):
            continue  # Unit is partially or fully allocated

        # Check size constraint
        if unit.size < required_size:
            continue  # Too small

        # Connectivity constraint is now soft (not hard filter)
        # We'll penalize low connectivity in scoring instead

        # Compute combined score
        size_score = score_for_size(unit, required_size)

        # Connectivity score (penalize if below threshold but don't exclude)
        connectivity_score = min(1.0, unit.connectivity / max(min_connectivity, 0.1))

        base_score = unit.score

        # Weighted combination - emphasize connectivity more
        combined_score = (
            0.2 * size_score +
            0.4 * connectivity_score +  # Increased weight
            0.4 * base_score
        )

        candidates.append((unit, combined_score))

    # Sort by score (descending)
    candidates.sort(key=lambda x: x[1], reverse=True)

    return candidates


def score_per_qubit(atomic_unit: AtomicUnit) -> float:
    """
    Compute score per qubit (for greedy set packing).

    Args:
        atomic_unit: AtomicUnit to score

    Returns:
        Score per qubit (higher is better for greedy selection)
    """
    if atomic_unit.size == 0:
        return 0.0

    return atomic_unit.score / atomic_unit.size
