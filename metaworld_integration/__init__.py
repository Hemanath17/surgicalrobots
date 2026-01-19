"""
Meta-World Integration Module

Provides integration between Meta-World and DEX-BlackDROPS-WhiteBox.
"""

from .utils.task_detector import (
    is_metaworld_task,
    is_surrol_task,
    get_task_type,
    should_disable_whitebox
)

__all__ = [
    'is_metaworld_task',
    'is_surrol_task',
    'get_task_type',
    'should_disable_whitebox',
]
