"""
Task Detection Utility

Auto-detects whether current task is Meta-World or SurRoL.
Used to automatically disable WhiteBox for Meta-World tasks.
"""

import re
from typing import Optional


def is_metaworld_task(task_name: str) -> bool:
    """
    Detects if a task is a Meta-World task based on task name patterns.
    
    Args:
        task_name: Name of the task (e.g., "MT10", "reach-v2", "MetaWorld-MT10")
    
    Returns:
        True if task is Meta-World, False otherwise
    """
    if not task_name:
        return False
    
    task_name_lower = task_name.lower()
    
    # Meta-World patterns
    metaworld_patterns = [
        r'mt\d+',  # MT10, MT50, MT1, etc.
        r'metaworld',
        r'reach-v\d+',
        r'push-v\d+',
        r'pick-place-v\d+',
        r'door-open-v\d+',
        r'drawer-open-v\d+',
        r'drawer-close-v\d+',
        r'button-press-v\d+',
        r'peg-insert-side-v\d+',
        r'window-open-v\d+',
        r'window-close-v\d+',
    ]
    
    for pattern in metaworld_patterns:
        if re.search(pattern, task_name_lower):
            return True
    
    return False


def is_surrol_task(task_name: str) -> bool:
    """
    Detects if a task is a SurRoL task based on task name patterns.
    
    Args:
        task_name: Name of the task (e.g., "NeedlePick-v0", "PegTransfer-v0")
    
    Returns:
        True if task is SurRoL, False otherwise
    """
    if not task_name:
        return False
    
    task_name_lower = task_name.lower()
    
    # SurRoL patterns
    surrol_patterns = [
        r'needle',
        r'peg',
        r'gauze',
        r'tissue',
        r'regrasp',
        r'surrol',
    ]
    
    for pattern in surrol_patterns:
        if re.search(pattern, task_name_lower):
            return True
    
    return False


def get_task_type(task_name: str) -> str:
    """
    Determines the task type (Meta-World, SurRoL, or Unknown).
    
    Args:
        task_name: Name of the task
    
    Returns:
        'metaworld', 'surrol', or 'unknown'
    """
    if is_metaworld_task(task_name):
        return 'metaworld'
    elif is_surrol_task(task_name):
        return 'surrol'
    else:
        return 'unknown'


def should_disable_whitebox(task_name: str) -> bool:
    """
    Determines if WhiteBox should be disabled for a given task.
    WhiteBox is disabled for Meta-World tasks (no task-specific physics).
    
    Args:
        task_name: Name of the task
    
    Returns:
        True if WhiteBox should be disabled, False otherwise
    """
    return is_metaworld_task(task_name)
