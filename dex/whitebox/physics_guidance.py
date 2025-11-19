"""
Physics Guidance Module
Integrates physics knowledge for action validation and guidance
"""

import numpy as np
import torch
from typing import Optional, Dict, Tuple, List
from ..utils.general_utils import AttrDict
from .kinematics_wrapper import KinematicsWrapper


class PhysicsGuidance:
    """
    Physics guidance module that validates and guides actions using physics knowledge.
    Combines white box (known physics) with black box (learned policy).
    """
    
    def __init__(self, workspace_limits: np.ndarray, action_dim: int, config: AttrDict):
        """
        Initialize physics guidance module.
        
        Args:
            workspace_limits: Workspace boundaries
            action_dim: Action dimension
            config: Configuration dictionary with physics parameters
        """
        self.config = config
        self.kinematics = KinematicsWrapper(workspace_limits, action_dim)
        self.action_dim = action_dim
        
        # Physics guidance parameters
        self.enabled = config.get('enabled', True)
        self.use_kinematics = config.get('use_kinematics', True)
        self.use_workspace_constraints = config.get('use_workspace_constraints', True)
        self.use_force_limits = config.get('use_force_limits', False)
        
        # Fusion weights
        self.physics_weight = config.get('physics_weight', 0.3)
        self.physics_anneal_start = config.get('physics_anneal_start', 10000)
        self.physics_anneal_end = config.get('physics_anneal_end', 40000)
        
        # Constraint penalties
        self.constraint_penalty = config.get('constraint_penalty', 0.1)
        self.workspace_penalty = config.get('workspace_penalty', 1.0)
        self.collision_penalty = config.get('collision_penalty', 2.0)
        
        # Action magnitude limits
        self.max_step_size = config.get('max_step_size', 0.05)
        self.violation_threshold = config.get('violation_threshold', 0.01)  # Threshold for corrections
        
        # Adaptive physics weight
        self.adaptive_physics_weight = config.get('adaptive_physics_weight', False)
        self.physics_weight_min = config.get('physics_weight_min', 0.0)
        self.current_eval_sr = 0.0  # Will be updated based on performance
        
        # Statistics
        self.stats = {
            'n_validated': 0,
            'n_constrained': 0,
            'n_workspace_violations': 0,
            'n_magnitude_violations': 0
        }
        
        # Current update count (will be set externally)
        self.n_updates = 0
    
    def set_update_count(self, n_updates: int):
        """Update the current training step count for annealing."""
        self.n_updates = n_updates
    
    def set_eval_sr(self, eval_sr: float):
        """Update current evaluation success rate for adaptive physics weight."""
        self.current_eval_sr = eval_sr
    
    def _current_physics_weight(self) -> float:
        """Compute annealed physics weight based on update count and performance."""
        if not self.enabled:
            return 0.0
        
        # HARD-CODED: If adaptive is disabled and physics_weight is 0.01, keep it at exactly 1%
        if not self.adaptive_physics_weight and abs(self.physics_weight - 0.01) < 1e-6:
            # Keep at exactly 1% after episode 1000 (physics_anneal_start)
            if self.n_updates >= self.physics_anneal_start:
                return 0.01  # HARD-CODED: Exactly 1% intervention
            else:
                return 0.0  # No intervention before episode 1000
        
        # Base weight from annealing schedule
        if self.n_updates <= self.physics_anneal_start:
            base_weight = self.physics_weight
        elif self.n_updates >= self.physics_anneal_end:
            base_weight = 0.0  # Pure learning in late stage
        else:
            ratio = (self.n_updates - self.physics_anneal_start) / max(1, (self.physics_anneal_end - self.physics_anneal_start))
            base_weight = (1 - ratio) * self.physics_weight
        
        # Adaptive reduction based on performance
        if self.adaptive_physics_weight and base_weight > 0:
            # Reduce physics weight as performance improves
            # At 50% SR: full weight, at 90% SR: minimum weight
            if self.current_eval_sr >= 0.90:
                adaptive_factor = self.physics_weight_min / self.physics_weight if self.physics_weight > 0 else 0.0
            elif self.current_eval_sr >= 0.50:
                # Linear interpolation between 50% and 90%
                adaptive_factor = 1.0 - (self.current_eval_sr - 0.50) / 0.40 * (1.0 - self.physics_weight_min / self.physics_weight)
            else:
                adaptive_factor = 1.0  # Full weight when performance is low
            
            base_weight = base_weight * adaptive_factor
            base_weight = max(base_weight, self.physics_weight_min)  # Never go below minimum
        
        return base_weight
    
    def validate_action(self, current_state: np.ndarray, action: np.ndarray) -> Tuple[bool, np.ndarray, Dict]:
        """
        Validate action against physics constraints.
        
        Args:
            current_state: Current observation/state (should contain position info)
            action: Action to validate
            
        Returns:
            is_valid: Whether action is physics-valid
            corrected_action: Corrected action if invalid
            violation_info: Dictionary with violation details
        """
        if not self.enabled:
            return True, action, {}
        
        violation_info = {
            'workspace_violation': False,
            'magnitude_violation': False,
            'constraint_violation': False
        }
        
        corrected_action = action.copy()
        
        # Extract current position from state (assuming first 3 dims are position)
        # For NeedlePick: observation = [robot_pos(3), robot_euler(3), jaw(1), object_pos(3), ...]
        # So first 3 dims are indeed robot position
        # IMPORTANT: Positions in observation are SCALED (multiplied by SCALING factor, typically 5)
        if len(current_state) >= 3:
            current_pos = current_state[:3]
        else:
            # If state doesn't contain position, skip validation
            return True, action, violation_info
        
        # Skip validation if position seems invalid (all zeros or NaN)
        if np.allclose(current_pos, 0, atol=1e-6) or np.any(np.isnan(current_pos)):
            return True, action, violation_info
        
        # CRITICAL FIX: Unscale position if it appears scaled (NeedlePick uses SCALING=5)
        # Check if position values are > 1.0 (likely scaled), then unscale
        # Workspace limits in config are unscaled, so we need to unscale position for comparison
        # Actions are in [-1, 1] range, and env scales them by 0.01 * SCALING = 0.05
        # So actual delta in scaled space = action[:3] * 0.05
        # To get unscaled delta: action[:3] * 0.05 / 5.0 = action[:3] * 0.01
        if np.any(np.abs(current_pos) > 1.0):
            # Position appears scaled, unscale it (divide by 5 for NeedlePick)
            # This is a heuristic - ideally we'd get SCALING from env, but this works
            current_pos_unscaled = current_pos / 5.0
            # Convert action to unscaled delta
            # Action is in [-1, 1], env scales by 0.01 * 5 = 0.05, then we unscale by /5
            # So unscaled delta = action[:3] * 0.01
            action_unscaled = action.copy()
            if len(action) >= 3:
                action_unscaled[:3] = action[:3] * 0.01  # Convert to unscaled delta
        else:
            # Position not scaled, use as-is
            current_pos_unscaled = current_pos
            action_unscaled = action
        
        # Check workspace constraints (only apply if significantly out of bounds)
        if self.use_workspace_constraints:
            # Use unscaled position and action for workspace checking
            is_valid, projected_pos = self.kinematics.check_workspace_bounds(current_pos_unscaled, action_unscaled)
            # Only correct if significantly out of bounds (not just slightly)
            next_pos_unscaled = current_pos_unscaled[:3] + action_unscaled[:3]
            distance_out_of_bounds = np.maximum(
                np.maximum(0, self.kinematics.workspace_limits[:, 0] - next_pos_unscaled),
                np.maximum(0, next_pos_unscaled - self.kinematics.workspace_limits[:, 1])
            )
            # Only correct if more than violation_threshold out of bounds
            if np.any(distance_out_of_bounds > self.violation_threshold):
                violation_info['workspace_violation'] = True
                violation_info['constraint_violation'] = True
                corrected_action_unscaled = self.kinematics.project_to_workspace(current_pos_unscaled, action_unscaled)
                # Convert corrected action back to agent action space [-1, 1]
                # corrected_action_unscaled[:3] is the unscaled delta
                # To get back to agent space: delta_unscaled / 0.01 = action_value
                corrected_action = corrected_action.copy()
                if len(corrected_action) >= 3:
                    # Convert unscaled delta back to action space
                    corrected_action[:3] = corrected_action_unscaled[:3] / 0.01
                    # Clip to action space bounds
                    corrected_action[:3] = np.clip(corrected_action[:3], -1.0, 1.0)
                self.stats['n_workspace_violations'] += 1
            # If slightly out of bounds, allow it (lenient)
            elif not is_valid:
                # Allow small violations
                pass
        
        # Check action magnitude (only clip if extremely large)
        # Note: Check unscaled action delta magnitude
        # Skip if kinematics disabled
        if self.use_kinematics:
            # Use a more lenient threshold (2x the max_step_size before clipping)
            # Check unscaled action delta magnitude
            lenient_max = self.max_step_size * 2.0
            is_valid, clipped_action_unscaled = self.kinematics.validate_action_magnitude(action_unscaled, lenient_max)
            if not is_valid:
                # Only mark as violation if it's really large
                position_magnitude = np.linalg.norm(action_unscaled[:3])
                if position_magnitude > self.max_step_size * 3.0:  # Very large actions only
                    violation_info['magnitude_violation'] = True
                    violation_info['constraint_violation'] = True
                    # Convert clipped unscaled delta back to action space
                    corrected_action = corrected_action.copy()
                    if len(corrected_action) >= 3:
                        corrected_action[:3] = clipped_action_unscaled[:3] / 0.01
                        corrected_action[:3] = np.clip(corrected_action[:3], -1.0, 1.0)
                    self.stats['n_magnitude_violations'] += 1
                # Otherwise, allow it (lenient)
        
        # Update statistics
        self.stats['n_validated'] += 1
        if violation_info['constraint_violation']:
            self.stats['n_constrained'] += 1
        
        is_valid = not violation_info['constraint_violation']
        return is_valid, corrected_action, violation_info
    
    def compute_physics_penalty(self, violation_info: Dict) -> float:
        """
        Compute penalty for physics violations.
        
        Args:
            violation_info: Dictionary with violation details
            
        Returns:
            penalty: Penalty value
        """
        if not self.enabled:
            return 0.0
        
        penalty = 0.0
        if violation_info.get('workspace_violation', False):
            penalty += self.workspace_penalty
        if violation_info.get('magnitude_violation', False):
            penalty += self.constraint_penalty
        
        return penalty
    
    def apply_physics_constraints(self, actions: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        """
        Apply physics constraints to batch of actions.
        
        Args:
            actions: Batch of actions [batch_size, action_dim]
            states: Batch of states [batch_size, state_dim]
            
        Returns:
            constrained_actions: Physics-constrained actions
        """
        if not self.enabled:
            return actions
        
        actions_np = actions.detach().cpu().numpy()
        states_np = states.detach().cpu().numpy()
        constrained_actions = actions_np.copy()
        
        for i in range(len(actions_np)):
            _, corrected_action, _ = self.validate_action(states_np[i], actions_np[i])
            constrained_actions[i] = corrected_action
        
        return torch.tensor(constrained_actions, dtype=actions.dtype, device=actions.device)
    
    def get_guidance_bonus(self, actions: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        """
        Compute physics guidance bonus for actions.
        Higher bonus for actions that are physics-valid and well-constrained.
        
        Args:
            actions: Batch of actions [batch_size, action_dim]
            states: Batch of states [batch_size, state_dim]
            
        Returns:
            bonus: Guidance bonus [batch_size, 1]
        """
        if not self.enabled:
            return torch.zeros(actions.shape[0], 1, device=actions.device)
        
        physics_weight = self._current_physics_weight()
        if physics_weight <= 0:
            return torch.zeros(actions.shape[0], 1, device=actions.device)
        
        actions_np = actions.detach().cpu().numpy()
        states_np = states.detach().cpu().numpy()
        bonuses = []
        
        for i in range(len(actions_np)):
            is_valid, _, violation_info = self.validate_action(states_np[i], actions_np[i])
            
            if is_valid:
                # Bonus for valid actions
                bonus = physics_weight * 0.1  # Small positive bonus
            else:
                # Penalty for invalid actions
                penalty = self.compute_physics_penalty(violation_info)
                bonus = -penalty * physics_weight
            
            bonuses.append(bonus)
        
        return torch.tensor(bonuses, dtype=actions.dtype, device=actions.device).unsqueeze(1)
    
    def get_stats(self) -> Dict:
        """Get statistics about physics validation."""
        stats = self.stats.copy()
        if stats['n_validated'] > 0:
            stats['constraint_rate'] = stats['n_constrained'] / stats['n_validated']
            stats['workspace_violation_rate'] = stats['n_workspace_violations'] / stats['n_validated']
            stats['magnitude_violation_rate'] = stats['n_magnitude_violations'] / stats['n_validated']
        else:
            stats['constraint_rate'] = 0.0
            stats['workspace_violation_rate'] = 0.0
            stats['magnitude_violation_rate'] = 0.0
        return stats
    
    def reset_stats(self):
        """Reset statistics."""
        self.stats = {
            'n_validated': 0,
            'n_constrained': 0,
            'n_workspace_violations': 0,
            'n_magnitude_violations': 0
        }

