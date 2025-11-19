"""
Task-specific physics for PegTransfer task
"""

import numpy as np
from typing import Dict, Tuple, Optional
from .base_task_physics import BaseTaskPhysics


class PegTransferPhysics(BaseTaskPhysics):
    """
    Physics knowledge for PegTransfer task:
    - Vertical insertion constraints
    - Alignment tolerances
    - Insertion depth limits
    """
    
    def __init__(self, config: Dict):
        super().__init__(config)
        
        # Peg insertion parameters
        self.insertion_angle_tolerance = config.get('insertion_angle_tolerance', 0.1)  # radians
        self.vertical_alignment_tolerance = config.get('vertical_alignment_tolerance', 0.15)  # radians
        self.max_insertion_speed = config.get('max_insertion_speed', 0.01)  # m/s
        self.insertion_depth_limit = config.get('insertion_depth_limit', 0.05)  # meters
        
        # Transfer constraints
        self.horizontal_movement_speed = config.get('horizontal_movement_speed', 0.03)  # m/s
        self.lift_height = config.get('lift_height', 0.02)  # meters above peg board
    
    def validate_task_action(self, state: np.ndarray, action: np.ndarray,
                            goal: Optional[np.ndarray] = None) -> Tuple[bool, np.ndarray, Dict]:
        """
        Validate action for PegTransfer-specific constraints.
        
        For PegTransfer, we check:
        - Insertion should be mostly vertical (small orientation changes)
        - Approach speed should be slow for insertion
        - Horizontal movement should be smooth
        """
        if not self.enabled:
            return True, action, {}
        
        violation_info = {
            'insertion_angle_violation': False,
            'insertion_speed_violation': False,
            'alignment_violation': False
        }
        
        corrected_action = action.copy()
        
        # Check vertical alignment (action[3] is orientation change)
        # For insertion, we want minimal orientation change
        if abs(action[3]) > self.insertion_angle_tolerance:
            violation_info['insertion_angle_violation'] = True
            violation_info['alignment_violation'] = True
            # Soft correction: reduce orientation change
            corrected_action[3] = np.clip(action[3], -self.insertion_angle_tolerance, self.insertion_angle_tolerance)
        
        # Check insertion speed (vertical movement, action[2] is dz)
        if action[2] < 0:  # Moving down (insertion)
            if abs(action[2]) > self.max_insertion_speed:
                violation_info['insertion_speed_violation'] = True
                # Soft correction: limit insertion speed
                corrected_action[2] = -min(abs(action[2]), self.max_insertion_speed)
        
        # Check horizontal movement speed
        horizontal_magnitude = np.linalg.norm(action[:2])
        if horizontal_magnitude > self.horizontal_movement_speed * 1.5:
            violation_info['alignment_violation'] = True
            # Soft correction: limit horizontal speed
            scale = (self.horizontal_movement_speed * 1.5) / horizontal_magnitude
            corrected_action[:2] = action[:2] * scale
        
        is_valid = not any(violation_info.values())
        return is_valid, corrected_action, violation_info
    
    def compute_task_guidance(self, state: np.ndarray, goal: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        """
        Compute guidance action for PegTransfer.
        
        Suggests:
        - Vertical approach for insertion
        - Slow insertion speed
        - Minimal orientation changes during insertion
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
        
        # For insertion, prefer vertical movement
        # Check if we're close to goal (insertion phase)
        vertical_distance = abs(goal_pos[2] - current_pos[2])
        horizontal_distance = np.linalg.norm(goal_pos[:2] - current_pos[:2])
        
        guidance_action = np.zeros(5)  # Assuming 5D action space
        
        if vertical_distance < 0.02 and horizontal_distance < 0.01:  # Insertion phase
            # Slow vertical insertion
            guidance_action[2] = -self.max_insertion_speed  # Move down slowly
            guidance_action[:2] = direction[:2] * 0.005  # Small horizontal corrections
            guidance_action[3] = 0.0  # No orientation change during insertion
        elif horizontal_distance > 0.01:  # Approach phase
            # Move horizontally towards goal
            guidance_action[:2] = direction[:2] * self.horizontal_movement_speed
            # Lift if too low
            if current_pos[2] < goal_pos[2] + self.lift_height:
                guidance_action[2] = 0.01  # Lift slightly
        else:  # Align phase
            # Fine horizontal alignment
            guidance_action[:2] = direction[:2] * 0.01
            guidance_action[2] = 0.0  # Maintain height
        
        # Gripper action (keep closed during transfer)
        guidance_action[4] = -0.5  # Keep gripper closed
        
        return guidance_action
    
    def get_task_penalty(self, violation_info: Dict) -> float:
        """Compute penalty for PegTransfer violations."""
        penalty = 0.0
        if violation_info.get('insertion_angle_violation', False):
            penalty += 0.8  # High penalty for bad insertion angle
        if violation_info.get('insertion_speed_violation', False):
            penalty += 0.5
        if violation_info.get('alignment_violation', False):
            penalty += 0.3
        return penalty

