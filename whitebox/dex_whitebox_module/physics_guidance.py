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
    
    def _current_physics_weight(self) -> float:
        """Compute annealed physics weight based on update count."""
        if not self.enabled:
            return 0.0
        
        if self.n_updates <= self.physics_anneal_start:
            return self.physics_weight
        if self.n_updates >= self.physics_anneal_end:
            return 0.0  # Pure learning in late stage
        
        ratio = (self.n_updates - self.physics_anneal_start) / max(1, (self.physics_anneal_end - self.physics_anneal_start))
        return (1 - ratio) * self.physics_weight
    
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
        # This is a heuristic - may need adjustment based on actual state representation
        if len(current_state) >= 3:
            current_pos = current_state[:3]
        else:
            # If state doesn't contain position, skip validation
            return True, action, violation_info
        
        # Check workspace constraints
        if self.use_workspace_constraints:
            is_valid, projected_pos = self.kinematics.check_workspace_bounds(current_pos, action)
            if not is_valid:
                violation_info['workspace_violation'] = True
                violation_info['constraint_violation'] = True
                corrected_action = self.kinematics.project_to_workspace(current_pos, action)
                self.stats['n_workspace_violations'] += 1
        
        # Check action magnitude
        if self.use_kinematics:
            is_valid, clipped_action = self.kinematics.validate_action_magnitude(corrected_action, self.max_step_size)
            if not is_valid:
                violation_info['magnitude_violation'] = True
                violation_info['constraint_violation'] = True
                corrected_action = clipped_action
                self.stats['n_magnitude_violations'] += 1
        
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

