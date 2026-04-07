"""
Backend compiler integration module.

This module provides integration with Qiskit's transpiler and IBM Runtime,
enabling circuit compilation and execution on physical backends.
"""

from .circuit_combiner import (
    CircuitCombiner,
    MappingGenerator,
    combine_circuits_from_allocations,
)
from .qiskit_backend import (
    DynQJob,
    QiskitBackendRunner,
)

__all__ = [
    'CircuitCombiner',
    'MappingGenerator',
    'combine_circuits_from_allocations',
    'DynQJob',
    'QiskitBackendRunner',
]
