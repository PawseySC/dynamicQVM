"""
Offline analysis module for atomic unit discovery.

This module provides functionality for discovering atomic units from hardware
graphs through community detection, pattern analysis, and set packing.
"""

from .atomic_unit import AtomicUnit
from .community_detector import (
    discover_atomic_units,
    detect_communities_louvain,
    communities_to_atomic_units,
    refine_atomic_units,
)
from .scoring import (
    score_atomic_unit,
    compute_uniformity,
    score_for_size,
    score_for_demand,
    rank_atomic_units_for_job,
    score_per_qubit,
)
from .set_packing import (
    greedy_set_packing,
    select_non_overlapping_units,
    build_conflict_graph,
    analyze_packing_quality,
)

__all__ = [
    # Core classes
    'AtomicUnit',

    # Community detection
    'discover_atomic_units',
    'detect_communities_louvain',
    'communities_to_atomic_units',
    'refine_atomic_units',

    # Scoring
    'score_atomic_unit',
    'compute_uniformity',
    'score_for_size',
    'score_for_demand',
    'rank_atomic_units_for_job',
    'score_per_qubit',

    # Set packing
    'greedy_set_packing',
    'select_non_overlapping_units',
    'build_conflict_graph',
    'analyze_packing_quality',
]
