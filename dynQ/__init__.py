"""
DynQ: Topology-Agnostic Quantum Virtual Machine Hypervisor

A modular system for allocating quantum virtual machines on heterogeneous
quantum hardware using graph-based community detection and set packing.
"""

__version__ = "0.1.0"

# Public API
from .api import (
    DynQHypervisor,
    LogicalQVMRequest,
    AllocationResult,
)

# Core components (for advanced users)
from .graph import HardwareGraph, QubitProperties, CouplerProperties
from .offline import AtomicUnit, discover_atomic_units
from .online import QVMAllocator, AllocationState

__all__ = [
    # Main API
    'DynQHypervisor',
    'LogicalQVMRequest',
    'AllocationResult',

    # Core components
    'HardwareGraph',
    'QubitProperties',
    'CouplerProperties',
    'AtomicUnit',
    'discover_atomic_units',
    'QVMAllocator',
    'AllocationState',
]
