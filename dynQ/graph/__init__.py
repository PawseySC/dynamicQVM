"""
Graph representations for quantum hardware.

This module provides graph-based abstractions for modeling physical quantum
devices, supporting topology-agnostic QVM allocation and scheduling.
"""

from .hardware_graph import HardwareGraph, QubitProperties, CouplerProperties
from .subgraph_utils import (
    extract_connected_component,
    find_densest_subgraph,
    compute_subgraph_quality,
    partition_graph_by_size,
    get_diameter,
    get_average_shortest_path,
    merge_regions,
    find_best_region_for_circuit,
)

__all__ = [
    'HardwareGraph',
    'QubitProperties',
    'CouplerProperties',
    'extract_connected_component',
    'find_densest_subgraph',
    'compute_subgraph_quality',
    'partition_graph_by_size',
    'get_diameter',
    'get_average_shortest_path',
    'merge_regions',
    'find_best_region_for_circuit',
]
