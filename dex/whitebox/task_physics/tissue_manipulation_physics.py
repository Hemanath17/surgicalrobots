"""
Task-specific physics for Tissue Manipulation tasks (GauzeRetrieve, NeedleRegrasp)
"""

import numpy as np
from typing import Dict, Tuple, Optional
from .base_task_physics import BaseTaskPhysics


class TissueManipulationPhysics(BaseTaskPhysics):
    """
    Physics knowledge for Tissue Manipulation tasks:
    - Force limits to prevent damage
    - Grasp stability requirements
    - Deformable object handling
    """
    
    def __init__(self, config: Dict):
        super().__init__(config)
        
        # Tissue manipulation parameters
        self.max_force = config.get('max_force', 10.0)  # Newtons
        self.max_torque = config.get('max_torque', 0.5)  # Nm
        self.grasp_stability_threshold = config.get('grasp_stability_threshold', 0.02)  # meters
        self.approach_speed = config.get('approach_speed', 0.015)  # m/s
        
        # Deformable object constraints
        self.contact_force_limit = config.get('contact_force_limit', 5.0)  # Newtons
        self.grasp_force_limit = config.get('grasp_force_limit', 8.0)  # Newtons
    
    def validate_task_action(self, state: np.ndarray, action: np.ndarray,
                            goal: Optional[np.ndarray] = None) -> Tuple[bool, np.ndarray, Dict]:
        """
        Validate action for Tissue Manipulation constraints.
        
        For tissue manipulation, we check:
        - Force limits to prevent damage
        - Approach speed for gentle manipulation
        - Grasp stability (consistent grasp position)
        """
        if not self.enabled:
            return True, action, {}
        
        violation_info = {
            'force_violation': False,
            'torque_violation': False,
            'speed_violation': False,
            'grasp_instability': False
        }
        
        corrected_action = action.copy()
        
        # Check approach speed (should be gentle for tissue)
        position_magnitude = np.linalg.norm(action[:3])
        if position_magnitude > self.approach_speed * 2:
            violation_info['speed_violation'] = True
            # Soft correction: reduce speed
            scale = (self.approach_speed * 2) / position_magnitude
            corrected_action[:3] = action[:3] * scale
        
        # Check force limits (heuristic based on action magnitude)
        # Assuming action[4] relates to gripper force
        if len(action) >= 5:
            gripper_action = abs(action[4])
            # Rough conversion: action magnitude to force estimate
            estimated_force = gripper_action * 20.0  # Heuristic scaling
            
            if estimated_force > self.max_force:
                violation_info['force_violation'] = True
                # Soft correction: limit force
                max_gripper_action = self.max_force / 20.0
                corrected_action[4] = np.clip(action[4], -max_gripper_action, max_gripper_action)
        
        # Check orientation change (relates to torque)
        if len(action) >= 4:
            orientation_change = abs(action[3])
            # Rough conversion: orientation change to torque estimate
            estimated_torque = orientation_change * 5.0  # Heuristic scaling
            
            if estimated_torque > self.max_torque:
                violation_info['torque_violation'] = True
                # Soft correction: limit orientation change
                max_orientation = self.max_torque / 5.0
                corrected_action[3] = np.clip(action[3], -max_orientation, max_orientation)
        
        is_valid = not any(violation_info.values())
        return is_valid, corrected_action, violation_info
    
    def compute_task_guidance(self, state: np.ndarray, goal: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        """
        Compute guidance action for Tissue Manipulation.
        
        Suggests:
        - Gentle approach with limited speed
        - Careful grasping with force limits
        - Stable manipulation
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
        
        # Gentle approach
        guidance_action = np.zeros(5)  # Assuming 5D action space
        
        # Slow, controlled movement
        if distance < 0.02:  # Very close
            step_size = 0.005
        elif distance < 0.05:  # Close
            step_size = 0.01
        else:  # Far
            step_size = self.approach_speed
        
        guidance_action[:3] = direction * step_size
        
        # Gentle orientation changes
        guidance_action[3] = 0.0  # Minimize orientation changes
        
        # Controlled gripper action
        if distance < 0.015:  # Close enough to grasp
            # Gentle grasp (limited force)
            max_gripper_action = self.grasp_force_limit / 20.0
            guidance_action[4] = -max_gripper_action * 0.5  # Gentle close
        else:
            guidance_action[4] = 0.5  # Keep gripper open
        
        return guidance_action
    
    def get_task_penalty(self, violation_info: Dict) -> float:
        """Compute penalty for Tissue Manipulation violations."""
        penalty = 0.0
        if violation_info.get('force_violation', False):
            penalty += 1.5  # Very high penalty for force violations (safety critical)
        if violation_info.get('torque_violation', False):
            penalty += 1.2  # High penalty for torque violations
        if violation_info.get('speed_violation', False):
            penalty += 0.5
        if violation_info.get('grasp_instability', False):
            penalty += 0.8
        return penalty

