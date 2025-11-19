"""
Kinematics Wrapper for Robot Physics Validation
Provides interface to robot kinematics for physics-guided action validation
"""

import numpy as np
from typing import Optional, Tuple, List
import warnings


class KinematicsWrapper:
    """
    Wrapper for robot kinematics operations.
    Provides physics validation without direct access to robot instance.
    """
    
    def __init__(self, workspace_limits: np.ndarray, action_dim: int = 5):
        """
        Initialize kinematics wrapper.
        
        Args:
            workspace_limits: Workspace boundaries [[x_min, x_max], [y_min, y_max], [z_min, z_max]]
            action_dim: Action dimension (default 5 for PSM: dx, dy, dz, dyaw/dpitch, open/close)
        """
        self.workspace_limits = np.array(workspace_limits)
        self.action_dim = action_dim
        self._workspace_margin = 0.01  # Safety margin for workspace boundaries
        
    def check_workspace_bounds(self, current_pos: np.ndarray, action: np.ndarray) -> Tuple[bool, np.ndarray]:
        """
        Check if action keeps end-effector within workspace bounds.
        
        Args:
            current_pos: Current end-effector position [x, y, z]
            action: Action vector [dx, dy, dz, ...]
            
        Returns:
            is_valid: Whether action is within workspace
            projected_pos: Projected position (clipped to workspace if invalid)
        """
        if len(current_pos) < 3 or len(action) < 3:
            return True, current_pos + action[:min(3, len(action))]
            
        next_pos = current_pos[:3] + action[:3]
        projected_pos = np.clip(
            next_pos,
            self.workspace_limits[:, 0] + self._workspace_margin,
            self.workspace_limits[:, 1] - self._workspace_margin
        )
        
        is_valid = np.allclose(next_pos, projected_pos, atol=1e-6)
        return is_valid, projected_pos
    
    def project_to_workspace(self, current_pos: np.ndarray, action: np.ndarray) -> np.ndarray:
        """
        Project action to ensure workspace compliance.
        
        Args:
            current_pos: Current end-effector position [x, y, z]
            action: Action vector [dx, dy, dz, ...]
            
        Returns:
            projected_action: Action clipped to workspace bounds
        """
        if len(current_pos) < 3 or len(action) < 3:
            return action
            
        next_pos = current_pos[:3] + action[:3]
        projected_pos = np.clip(
            next_pos,
            self.workspace_limits[:, 0] + self._workspace_margin,
            self.workspace_limits[:, 1] - self._workspace_margin
        )
        
        projected_action = action.copy()
        projected_action[:3] = projected_pos - current_pos[:3]
        return projected_action
    
    def validate_action_magnitude(self, action: np.ndarray, max_step_size: float = 0.05) -> Tuple[bool, np.ndarray]:
        """
        Validate and clip action magnitude to prevent large jumps.
        
        Args:
            action: Action vector
            max_step_size: Maximum allowed step size per dimension
            
        Returns:
            is_valid: Whether action magnitude is acceptable
            clipped_action: Clipped action if magnitude too large
        """
        if len(action) < 3:
            return True, action
            
        position_action = action[:3]
        magnitude = np.linalg.norm(position_action)
        
        if magnitude > max_step_size:
            scale = max_step_size / magnitude
            clipped_action = action.copy()
            clipped_action[:3] = position_action * scale
            return False, clipped_action
        
        return True, action
    
    def compute_safe_action(self, current_pos: np.ndarray, desired_action: np.ndarray, 
                           max_step_size: float = 0.05) -> np.ndarray:
        """
        Compute safe action that respects workspace and magnitude constraints.
        
        Args:
            current_pos: Current end-effector position [x, y, z]
            desired_action: Desired action from policy
            max_step_size: Maximum step size
            
        Returns:
            safe_action: Physics-valid action
        """
        action = desired_action.copy()
        
        # Clip magnitude first
        _, action = self.validate_action_magnitude(action, max_step_size)
        
        # Project to workspace
        action = self.project_to_workspace(current_pos, action)
        
        return action
    
    def estimate_reachability(self, current_pos: np.ndarray, target_pos: np.ndarray) -> float:
        """
        Estimate reachability score (0-1) for target position.
        
        Args:
            current_pos: Current position [x, y, z]
            target_pos: Target position [x, y, z]
            
        Returns:
            reachability_score: 1.0 if reachable, 0.0 if out of workspace
        """
        if len(current_pos) < 3 or len(target_pos) < 3:
            return 1.0
            
        # Check if target is within workspace
        within_bounds = np.all(
            (target_pos[:3] >= self.workspace_limits[:, 0] + self._workspace_margin) &
            (target_pos[:3] <= self.workspace_limits[:, 1] - self._workspace_margin)
        )
        
        if not within_bounds:
            return 0.0
        
        # Check distance (very far targets may be unreachable)
        distance = np.linalg.norm(target_pos[:3] - current_pos[:3])
        max_reach = np.linalg.norm(self.workspace_limits[:, 1] - self.workspace_limits[:, 0])
        
        if distance > max_reach * 0.8:  # Conservative estimate
            return 0.5
        
        return 1.0

