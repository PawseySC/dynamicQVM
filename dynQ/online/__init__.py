"""
Online allocation and scheduling module.

This module provides runtime allocation of QVM regions to programs.
"""

from .allocation_state import AllocationState, AllocationHistory
from .allocator import QVMAllocator

__all__ = [
    'AllocationState',
    'AllocationHistory',
    'QVMAllocator',
]
