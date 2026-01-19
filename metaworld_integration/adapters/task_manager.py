"""
Meta-World Task Manager

Manages multiple Meta-World tasks for multi-task training.
Handles task switching, task sampling, and task-specific configurations.
"""

from typing import List, Optional, Dict, Any
import numpy as np


class TaskManager:
    """
    Manages multiple Meta-World tasks for multi-task pre-training.
    """
    
    def __init__(self, task_names: List[str], sampling_strategy: str = "uniform"):
        """
        Initialize task manager.
        
        Args:
            task_names: List of task names
            sampling_strategy: Task sampling strategy ("uniform", "curriculum")
        """
        self.task_names = task_names
        self.sampling_strategy = sampling_strategy
        self.task_counts = {task: 0 for task in task_names}
        self.current_task_idx = 0
    
    def sample_task(self) -> str:
        """
        Sample a task based on the sampling strategy.
        
        Returns:
            Task name
        """
        if self.sampling_strategy == "uniform":
            return np.random.choice(self.task_names)
        elif self.sampling_strategy == "round_robin":
            task = self.task_names[self.current_task_idx]
            self.current_task_idx = (self.current_task_idx + 1) % len(self.task_names)
            return task
        else:
            # Default to uniform
            return np.random.choice(self.task_names)
    
    def update_task_count(self, task_name: str):
        """Update the count for a task."""
        if task_name in self.task_counts:
            self.task_counts[task_name] += 1
    
    def get_task_stats(self) -> Dict[str, int]:
        """Get statistics about task usage."""
        return self.task_counts.copy()
