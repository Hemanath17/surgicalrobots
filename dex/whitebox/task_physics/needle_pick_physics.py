"""
Task-specific physics for NeedlePick task
"""

import numpy as np
from typing import Dict, Tuple, Optional
from .base_task_physics import BaseTaskPhysics


class NeedlePickPhysics(BaseTaskPhysics):
    """
    Physics knowledge for NeedlePick task:
    - Grasp pose constraints (needle orientation, approach angle)
    - Optimal grasp positions
    - Force limits for grasping
    """
    
    def __init__(self, config: Dict):
        super().__init__(config)
        
        # Needle-specific parameters
        self.grasp_tolerance = config.get('grasp_tolerance', 0.05)  # radians
        self.approach_angle_tolerance = config.get('approach_angle_tolerance', 0.2)  # radians
        self.max_grasp_force = config.get('max_grasp_force', 10.0)  # Newtons
        
        # Grasp constraints
        self.optimal_grasp_height = config.get('optimal_grasp_height', 0.01)  # meters above needle
        self.grasp_approach_speed = config.get('grasp_approach_speed', 0.02)  # m/s
    
    def validate_task_action(self, state: np.ndarray, action: np.ndarray,
                            goal: Optional[np.ndarray] = None) -> Tuple[bool, np.ndarray, Dict]:
        """
        Validate action for NeedlePick-specific constraints.
        
        For NeedlePick, we check:
        - Grasp action should approach needle from appropriate angle
        - Gripper closing should happen at appropriate distance
        - Action magnitude should be reasonable for precise manipulation
        """
        if not self.enabled:
            return True, action, {}
        
        violation_info = {
            'grasp_angle_violation': False,
            'grasp_distance_violation': False,
            'force_violation': False
        }
        
        corrected_action = action.copy()
        
        # Check if this is a grasping action (gripper closing)
        if len(action) >= 5 and action[4] < 0:  # Assuming action[4] is gripper (negative = close)
            # Validate approach angle (action[3] is orientation change)
            if abs(action[3]) > self.approach_angle_tolerance:
                violation_info['grasp_angle_violation'] = True
                # Soft correction: reduce orientation change
                corrected_action[3] = np.clip(action[3], -self.approach_angle_tolerance, self.approach_angle_tolerance)
            
            # Validate approach speed (position action magnitude)
            position_magnitude = np.linalg.norm(action[:3])
            if position_magnitude > self.grasp_approach_speed * 2:  # Allow 2x for flexibility
                violation_info['grasp_distance_violation'] = True
                # Soft correction: scale down approach speed
                scale = (self.grasp_approach_speed * 2) / position_magnitude
                corrected_action[:3] = action[:3] * scale
        
        # Check force limits (if action represents force)
        # This is a placeholder - actual force checking would need force sensors
        if len(action) >= 5 and abs(action[4]) > self.max_grasp_force / 10.0:  # Rough heuristic
            violation_info['force_violation'] = True
            corrected_action[4] = np.clip(action[4], -self.max_grasp_force / 10.0, self.max_grasp_force / 10.0)
        
        is_valid = not any(violation_info.values())
        return is_valid, corrected_action, violation_info
    
    def compute_task_guidance(self, state: np.ndarray, goal: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        """
        Compute guidance action for NeedlePick.
        
        Suggests:
        - Approach needle from above
        - Slow approach when near needle
        - Close gripper at optimal distance
        """
        if not self.enabled or goal is None:
            return None
        
        # Extract current position and goal position
        if len(state) < 3 or len(goal) < 3:
            return None
        
        current_pos = state[:3]
        goal_pos = goal[:3]
        
        # Compute direction to goal
        direction = goal_pos - current_pos
        distance = np.linalg.norm(direction)
        
        if distance < 1e-6:
            return None
        
        # Normalize direction
        direction = direction / distance
        
        # Suggest approach action
        # Slow down when close to goal (for precise grasping)
        if distance < 0.02:  # Very close
            step_size = 0.005
        elif distance < 0.05:  # Close
            step_size = 0.01
        else:  # Far
            step_size = 0.02
        
        guidance_action = np.zeros(5)  # Assuming 5D action space
        guidance_action[:3] = direction * step_size
        
        # Suggest gripper action based on distance
        if distance < 0.015:  # Close enough to grasp
            guidance_action[4] = -0.5  # Close gripper (negative = close)
        else:
            guidance_action[4] = 0.5  # Keep gripper open
        
        return guidance_action
    
    def get_task_penalty(self, violation_info: Dict) -> float:
        """Compute penalty for NeedlePick violations."""
        penalty = 0.0
        if violation_info.get('grasp_angle_violation', False):
            penalty += 0.5
        if violation_info.get('grasp_distance_violation', False):
            penalty += 0.3
        if violation_info.get('force_violation', False):
            penalty += 1.0  # High penalty for force violations
        return penalty

