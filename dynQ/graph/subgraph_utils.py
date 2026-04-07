"""
Utility functions for subgraph operations and graph analysis.
"""

from typing import Set, List, Dict, Tuple, Optional
import networkx as nx
from .hardware_graph import HardwareGraph


def extract_connected_component(
    hw_graph: HardwareGraph,
    seed_qubit: int,
    max_size: Optional[int] = None
) -> Set[int]:
    """
    Extract a connected component starting from a seed qubit.

    Args:
        hw_graph: HardwareGraph to extract from
        seed_qubit: Starting qubit
        max_size: Maximum number of qubits to include (None for unlimited)

    Returns:
        Set of qubit IDs in the connected component
    """
    if seed_qubit not in hw_graph.qubits:
        return set()

    # BFS to find connected component
    visited = {seed_qubit}
    queue = [seed_qubit]

    while queue and (max_size is None or len(visited) < max_size):
        current = queue.pop(0)
        for neighbor in hw_graph.get_neighbors(current):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)
                if max_size and len(visited) >= max_size:
                    break

    return visited


def find_densest_subgraph(
    hw_graph: HardwareGraph,
    target_size: int,
    seed_qubit: Optional[int] = None
) -> Set[int]:
    """
    Find a dense subgraph of approximately the target size.

    Uses a greedy algorithm:
    1. Start from seed qubit (or best qubit if not specified)
    2. Iteratively add neighbors that maximize edge density

    Args:
        hw_graph: HardwareGraph to search
        target_size: Desired number of qubits
        seed_qubit: Optional starting qubit (chooses best if None)

    Returns:
        Set of qubit IDs forming a dense subgraph
    """
    if target_size <= 0 or target_size > hw_graph.num_qubits:
        return set()

    # Choose seed qubit (highest degree if not specified)
    if seed_qubit is None:
        degrees = dict(hw_graph.graph.degree())
        seed_qubit = max(degrees.items(), key=lambda x: x[1])[0]

    selected = {seed_qubit}

    # Greedy expansion
    while len(selected) < target_size:
        best_candidate = None
        best_score = -1

        # Consider all neighbors of current selection
        candidates = set()
        for q in selected:
            candidates.update(hw_graph.get_neighbors(q))
        candidates -= selected  # Remove already selected

        if not candidates:
            break  # No more neighbors

        # Score each candidate by how many edges it adds
        for candidate in candidates:
            # Count edges from candidate to selected qubits
            edges_added = len(hw_graph.get_neighbors(candidate) & selected)
            if edges_added > best_score:
                best_score = edges_added
                best_candidate = candidate

        if best_candidate is not None:
            selected.add(best_candidate)
        else:
            break

    return selected


def compute_subgraph_quality(
    hw_graph: HardwareGraph,
    qubits: Set[int],
    weights: Optional[Dict[str, float]] = None
) -> float:
    """
    Compute overall quality score for a subgraph.

    Args:
        hw_graph: HardwareGraph containing the subgraph
        qubits: Set of qubit IDs in the subgraph
        weights: Optional weights for different metrics
            - 'connectivity': Weight for edge density (default 0.3)
            - 'gate_error': Weight for gate error (default 0.4)
            - 'readout_error': Weight for readout error (default 0.3)

    Returns:
        Quality score (higher is better, normalized 0-1)
    """
    if not qubits or len(qubits) == 0:
        return 0.0

    # Default weights
    if weights is None:
        weights = {
            'connectivity': 0.3,
            'gate_error': 0.4,
            'readout_error': 0.3
        }

    # Connectivity score (edge density)
    connectivity = hw_graph.connectivity_score(qubits)

    # Error scores (invert so lower error = higher score)
    gate_error = hw_graph.avg_gate_error(qubits)
    readout_error = hw_graph.avg_readout_error(qubits)

    # Invert errors (assuming errors are in range 0-1)
    gate_score = max(0, 1.0 - gate_error)
    readout_score = max(0, 1.0 - readout_error)

    # Weighted combination
    quality = (
        weights['connectivity'] * connectivity +
        weights['gate_error'] * gate_score +
        weights['readout_error'] * readout_score
    )

    return quality


def partition_graph_by_size(
    hw_graph: HardwareGraph,
    partition_size: int,
    overlap: int = 0
) -> List[Set[int]]:
    """
    Partition the hardware graph into regions of approximately equal size.

    Args:
        hw_graph: HardwareGraph to partition
        partition_size: Target size for each partition
        overlap: Number of qubits that can overlap between partitions

    Returns:
        List of qubit sets, each forming a partition
    """
    partitions = []
    remaining = set(hw_graph.qubits)

    while remaining:
        # Find densest subgraph among remaining qubits
        if len(remaining) <= partition_size:
            partitions.append(remaining)
            break

        # Choose seed from remaining qubits
        seed = max(remaining, key=lambda q: hw_graph.graph.degree(q))
        partition = find_densest_subgraph(hw_graph, partition_size, seed)

        # Ensure partition is subset of remaining
        partition = partition & remaining

        if not partition:
            # Fallback: just take next partition_size qubits
            partition = set(list(remaining)[:partition_size])

        partitions.append(partition)

        # Remove from remaining (with overlap support)
        if overlap > 0:
            # Keep some qubits for next partition
            to_remove = partition - set(list(partition)[:overlap])
        else:
            to_remove = partition

        remaining -= to_remove

    return partitions


def get_diameter(hw_graph: HardwareGraph, qubits: Optional[Set[int]] = None) -> int:
    """
    Compute diameter (longest shortest path) of the graph or subgraph.

    Args:
        hw_graph: HardwareGraph to analyze
        qubits: Optional subset (None for entire graph)

    Returns:
        Diameter (maximum shortest path length), or -1 if disconnected
    """
    if qubits is None:
        graph_to_check = hw_graph.graph
    else:
        graph_to_check = hw_graph.graph.subgraph(qubits)

    if not hw_graph.is_connected(qubits):
        return -1  # Disconnected

    try:
        if hw_graph.directed:
            # For directed graphs, use weak connectivity
            return nx.diameter(graph_to_check.to_undirected())
        else:
            return nx.diameter(graph_to_check)
    except:
        return -1


def get_average_shortest_path(
    hw_graph: HardwareGraph,
    qubits: Optional[Set[int]] = None
) -> float:
    """
    Compute average shortest path length in the graph or subgraph.

    Args:
        hw_graph: HardwareGraph to analyze
        qubits: Optional subset (None for entire graph)

    Returns:
        Average shortest path length, or -1 if disconnected
    """
    if qubits is None:
        graph_to_check = hw_graph.graph
    else:
        graph_to_check = hw_graph.graph.subgraph(qubits)

    if not hw_graph.is_connected(qubits):
        return -1.0  # Disconnected

    try:
        if hw_graph.directed:
            # For directed graphs, use weak connectivity
            return nx.average_shortest_path_length(graph_to_check.to_undirected())
        else:
            return nx.average_shortest_path_length(graph_to_check)
    except:
        return -1.0


def merge_regions(
    hw_graph: HardwareGraph,
    region1: Set[int],
    region2: Set[int]
) -> Tuple[Set[int], int]:
    """
    Merge two regions and count bridge qubits needed.

    Args:
        hw_graph: HardwareGraph containing the regions
        region1: First region (set of qubit IDs)
        region2: Second region (set of qubit IDs)

    Returns:
        Tuple of (merged_region, num_bridge_qubits)
        where merged_region includes any bridge qubits needed for connectivity
    """
    merged = region1 | region2

    # Check if already connected
    if hw_graph.is_connected(merged):
        return merged, 0

    # Find shortest path between regions
    min_path_length = float('inf')
    best_path = []

    for q1 in region1:
        for q2 in region2:
            try:
                path = nx.shortest_path(hw_graph.graph, q1, q2)
                if len(path) < min_path_length:
                    min_path_length = len(path)
                    best_path = path
            except nx.NetworkXNoPath:
                continue

    if best_path:
        # Add all qubits in the path
        bridge_qubits = set(best_path) - merged
        merged.update(best_path)
        return merged, len(bridge_qubits)
    else:
        # Cannot connect
        return merged, -1


def find_best_region_for_circuit(
    hw_graph: HardwareGraph,
    available_qubits: Set[int],
    required_size: int,
    min_connectivity: float = 0.5
) -> Optional[Set[int]]:
    """
    Find the best region for a circuit with specific requirements.

    Args:
        hw_graph: HardwareGraph to search
        available_qubits: Qubits currently not in use
        required_size: Number of qubits needed
        min_connectivity: Minimum required edge density

    Returns:
        Set of qubit IDs forming the best region, or None if impossible
    """
    if len(available_qubits) < required_size:
        return None

    best_region = None
    best_quality = -1

    # Try each available qubit as a seed
    for seed in available_qubits:
        # Build region greedily
        region = find_densest_subgraph(hw_graph, required_size, seed)

        # Ensure region is subset of available
        region = region & available_qubits

        if len(region) < required_size:
            continue  # Not enough qubits

        # Check connectivity constraint
        connectivity = hw_graph.connectivity_score(region)
        if connectivity < min_connectivity:
            continue

        # Compute quality
        quality = compute_subgraph_quality(hw_graph, region)

        if quality > best_quality:
            best_quality = quality
            best_region = region

    return best_region
