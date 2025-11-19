"""
Base class for task-specific physics handlers
"""

import numpy as np
from typing import Dict, Tuple, Optional
from abc import ABC, abstractmethod


class BaseTaskPhysics(ABC):
    """
    Base class for task-specific physics knowledge.
    Each task should inherit from this and implement task-specific constraints.
    """
    
    def __init__(self, config: Dict):
        """
        Initialize task physics handler.
        
        Args:
            config: Task-specific configuration
        """
        self.config = config
        self.enabled = config.get('enabled', True)
    
    @abstractmethod
    def validate_task_action(self, state: np.ndarray, action: np.ndarray, 
                            goal: Optional[np.ndarray] = None) -> Tuple[bool, np.ndarray, Dict]:
        """
        Validate action for task-specific constraints.
        
        Args:
            state: Current state/observation
            action: Action to validate
            goal: Optional goal state
            
        Returns:
            is_valid: Whether action is valid for this task
            corrected_action: Corrected action if invalid
            task_info: Task-specific information
        """
        pass
    
    @abstractmethod
    def compute_task_guidance(self, state: np.ndarray, goal: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        """
        Compute task-specific action guidance.
        
        Args:
            state: Current state/observation
            goal: Optional goal state
            
        Returns:
            guidance_action: Suggested action based on task physics, or None
        """
        pass
    
    def get_task_penalty(self, violation_info: Dict) -> float:
        """
        Compute task-specific penalty for violations.
        
        Args:
            violation_info: Dictionary with violation details
            
        Returns:
            penalty: Penalty value
        """
        return 0.0

