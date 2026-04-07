"""
Community detection for hardware graph partitioning.
"""

from typing import List, Dict, Set, Optional
import networkx as nx

# Optional: python-louvain package (legacy).  NetworkX ≥ 3.0 ships its own
# louvain_communities, so we prefer that and only fall back to python-louvain
# when it is explicitly installed.
try:
    import community as _community_louvain  # python-louvain package
    _HAS_PYLOUVAIN = True
except ImportError:
    _HAS_PYLOUVAIN = False

# NetworkX built-in Louvain (nx >= 3.0)
_HAS_NX_LOUVAIN = hasattr(nx.community, 'louvain_communities')

HAS_LOUVAIN = _HAS_NX_LOUVAIN or _HAS_PYLOUVAIN

from ..graph.hardware_graph import HardwareGraph
from .atomic_unit import AtomicUnit
from .scoring import score_atomic_unit


def detect_communities_louvain(
    hw_graph: HardwareGraph,
    resolution: float = 1.0,
    weight_by_quality: bool = True
) -> Dict[int, int]:
    """
    Detect communities using the Louvain algorithm.

    Uses NetworkX's built-in ``louvain_communities`` (available in NetworkX ≥ 3.0)
    by default.  Falls back to ``python-louvain`` (``community`` package) if
    NetworkX's implementation is not available.

    Args:
        hw_graph: Hardware graph to partition
        resolution: Louvain resolution parameter (default 1.0)
            - Higher resolution: more, smaller communities
            - Lower resolution: fewer, larger communities
        weight_by_quality: Whether to weight edges by quality (inverse of error)

    Returns:
        Dictionary mapping qubit_id -> community_id
    """
    # Louvain requires an undirected graph; convert directed graphs
    graph = hw_graph.graph.to_undirected() if hw_graph.directed else hw_graph.graph.copy()

    if weight_by_quality:
        # Weight edges by inverse of gate error (higher quality = higher weight).
        # Edges without calibration data receive a neutral weight of 1.0 so they
        # do not artificially attract or repel during community detection.
        for q1, q2 in graph.edges():
            props = hw_graph.get_coupler_properties(q1, q2)
            if props and props.gate_error is not None:
                weight = 1.0 / (props.gate_error + 1e-6)
            else:
                weight = 1.0
            graph[q1][q2]['weight'] = weight

    # ── Prefer NetworkX built-in Louvain (no extra package needed) ──────────
    if _HAS_NX_LOUVAIN:
        communities = nx.community.louvain_communities(
            graph, weight='weight', resolution=resolution, seed=42
        )
        # Convert list-of-sets to {qubit: community_id} dict
        return {q: cid for cid, comm in enumerate(communities) for q in comm}

    # ── Fallback: python-louvain ─────────────────────────────────────────────
    if _HAS_PYLOUVAIN:
        return _community_louvain.best_partition(graph, resolution=resolution)

    # ── Last resort: connected components ────────────────────────────────────
    return _fallback_connected_components(hw_graph)


def _fallback_connected_components(hw_graph: HardwareGraph) -> Dict[int, int]:
    """
    Fallback: use connected components if Louvain not available.

    Args:
        hw_graph: Hardware graph to partition

    Returns:
        Dictionary mapping qubit_id -> component_id
    """
    if hw_graph.directed:
        components = list(nx.weakly_connected_components(hw_graph.graph))
    else:
        components = list(nx.connected_components(hw_graph.graph))

    partition = {}
    for community_id, component in enumerate(components):
        for qubit in component:
            partition[qubit] = community_id

    return partition


def communities_to_atomic_units(
    hw_graph: HardwareGraph,
    partition: Dict[int, int],
    min_size: int = 3,
    max_size: int = 50,
    score_weights: Optional[Dict[str, float]] = None
) -> List[AtomicUnit]:
    """
    Convert community partition to AtomicUnit objects.

    Args:
        hw_graph: Hardware graph
        partition: Dictionary mapping qubit_id -> community_id
        min_size: Minimum qubits per atomic unit (filter out small communities)
        max_size: Maximum qubits per atomic unit (split large communities)
        score_weights: Optional scoring weights

    Returns:
        List of AtomicUnit objects
    """
    # Group qubits by community
    communities: Dict[int, Set[int]] = {}
    for qubit, community_id in partition.items():
        if community_id not in communities:
            communities[community_id] = set()
        communities[community_id].add(qubit)

    # Convert to atomic units
    atomic_units = []

    for community_id, qubits in communities.items():
        # Filter by size
        if len(qubits) < min_size:
            continue  # Too small, skip

        if len(qubits) > max_size:
            # Too large, split into multiple units
            sub_units = _split_large_community(
                hw_graph, qubits, max_size, community_id
            )
            atomic_units.extend(sub_units)
        else:
            # Create atomic unit
            unit = _create_atomic_unit(
                hw_graph, qubits, f"comm_{community_id}", score_weights
            )
            atomic_units.append(unit)

    return atomic_units


def _split_large_community(
    hw_graph: HardwareGraph,
    qubits: Set[int],
    max_size: int,
    community_id: int
) -> List[AtomicUnit]:
    """
    Split a large community into multiple smaller atomic units.

    Args:
        hw_graph: Hardware graph
        qubits: Qubits in the large community
        max_size: Maximum size per unit
        community_id: ID of the original community

    Returns:
        List of smaller AtomicUnit objects
    """
    # Simple strategy: use BFS to create connected subsets
    units = []
    remaining = qubits.copy()
    unit_count = 0

    while remaining:
        # Pick seed (highest degree among remaining)
        subgraph = hw_graph.graph.subgraph(remaining)
        degrees = dict(subgraph.degree())
        if not degrees:
            break
        seed = max(degrees.items(), key=lambda x: x[1])[0]

        # BFS to build subset of max_size
        subset = {seed}
        queue = [seed]
        visited = {seed}

        while queue and len(subset) < max_size:
            current = queue.pop(0)
            for neighbor in hw_graph.get_neighbors(current):
                if neighbor in remaining and neighbor not in visited:
                    subset.add(neighbor)
                    visited.add(neighbor)
                    queue.append(neighbor)
                    if len(subset) >= max_size:
                        break

        # Create atomic unit from subset
        unit_id = f"comm_{community_id}_split{unit_count}"
        unit = _create_atomic_unit(hw_graph, subset, unit_id)
        units.append(unit)

        # Remove from remaining
        remaining -= subset
        unit_count += 1

    return units


def _create_atomic_unit(
    hw_graph: HardwareGraph,
    qubits: Set[int],
    unit_id: str,
    score_weights: Optional[Dict[str, float]] = None
) -> AtomicUnit:
    """
    Create an AtomicUnit from a set of qubits.

    Args:
        hw_graph: Hardware graph
        qubits: Set of qubit IDs
        unit_id: Unique identifier for the unit
        score_weights: Optional scoring weights

    Returns:
        AtomicUnit object
    """
    # Extract induced subgraph
    subgraph = hw_graph.induced_subgraph(qubits)

    # Compute score
    score = score_atomic_unit(hw_graph, qubits, score_weights)

    # Create metadata
    metadata = {
        'is_connected': subgraph.is_connected(),
        'connectivity': subgraph.connectivity_score(),
        'avg_gate_error': subgraph.avg_gate_error(),
        'avg_readout_error': subgraph.avg_readout_error(),
    }

    return AtomicUnit(
        unit_id=unit_id,
        qubits=qubits,
        subgraph=subgraph,
        score=score,
        metadata=metadata
    )


def discover_atomic_units(
    hw_graph: HardwareGraph,
    method: str = 'louvain',
    resolution: float = 1.0,
    min_size: int = 3,
    max_size: int = 50,
    score_weights: Optional[Dict[str, float]] = None
) -> List[AtomicUnit]:
    """
    Discover atomic units from hardware graph using community detection.

    This is the main entry point for offline atomic unit discovery.

    Args:
        hw_graph: Hardware graph to analyze
        method: Community detection method ('louvain' or 'components')
        resolution: Resolution parameter for Louvain (ignored for components)
        min_size: Minimum qubits per atomic unit
        max_size: Maximum qubits per atomic unit
        score_weights: Optional weights for scoring

    Returns:
        List of discovered AtomicUnit objects, sorted by score (descending)
    """
    # Detect communities
    if method == 'louvain' and HAS_LOUVAIN:
        partition = detect_communities_louvain(
            hw_graph, resolution=resolution, weight_by_quality=True
        )
    else:
        # Fallback to connected components
        partition = _fallback_connected_components(hw_graph)

    # If the entire graph was placed in a single community that is larger than
    # max_size, the graph has no clear modular structure (e.g. a sparse lattice
    # at low Louvain resolution, or a fully-connected simulator with uniform
    # weights).  Use topology-aware BFS splitting instead of a sequential flat
    # partition so that each resulting unit is a *connected* subgraph of the
    # hardware — critical for noise-aware routing on QPUs.
    num_communities = len(set(partition.values()))
    if num_communities == 1 and hw_graph.num_qubits > max_size:
        atomic_units = _split_large_community(hw_graph, hw_graph.qubits, max_size, 0)
        # Rename unit IDs to the standard "comm_N" convention
        for i, unit in enumerate(atomic_units):
            unit.unit_id = f"comm_{i}"
        atomic_units.sort(key=lambda u: u.score, reverse=True)
        return atomic_units

    # Convert to atomic units
    atomic_units = communities_to_atomic_units(
        hw_graph, partition, min_size, max_size, score_weights
    )

    # Sort by score (descending)
    atomic_units.sort(key=lambda u: u.score, reverse=True)

    return atomic_units


def refine_atomic_units(
    hw_graph: HardwareGraph,
    atomic_units: List[AtomicUnit],
    target_size: int,
    tolerance: float = 0.3
) -> List[AtomicUnit]:
    """
    Refine atomic units to better match a target size.

    This can merge small units or split large units to better match
    the typical job size.

    Args:
        hw_graph: Hardware graph
        atomic_units: Existing atomic units
        target_size: Desired size for atomic units
        tolerance: Acceptable size variation (fraction of target_size)

    Returns:
        Refined list of atomic units
    """
    min_acceptable = int(target_size * (1 - tolerance))
    max_acceptable = int(target_size * (1 + tolerance))

    refined = []

    for unit in atomic_units:
        if min_acceptable <= unit.size <= max_acceptable:
            # Already good size
            refined.append(unit)
        elif unit.size < min_acceptable:
            # Too small - could merge with neighbors (not implemented in Phase 1)
            refined.append(unit)  # Keep as-is for now
        else:
            # Too large - split.  Use a stable int derived from the unit_id
            # (unit.unit_id may contain non-numeric suffixes like "_split0").
            community_id_int = abs(hash(unit.unit_id)) % 100000
            sub_units = _split_large_community(
                hw_graph, unit.qubits, max_acceptable, community_id_int
            )
            refined.extend(sub_units)

    return refined
