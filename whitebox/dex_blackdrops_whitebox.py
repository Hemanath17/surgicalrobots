"""
DEX-BlackDROPS-WhiteBox Hybrid Agent
Combines DEX demonstration guidance + Black-DROPS uncertainty exploration + Half White Box physics
"""

import numpy as np
import torch
import torch.nn.functional as F

from ..utils.general_utils import AttrDict
from .dex_blackdrops import DEXBlackDROPS
from ..whitebox.physics_guidance import PhysicsGuidance
from ..whitebox.task_physics import (
    BaseTaskPhysics,
    NeedlePickPhysics,
    PegTransferPhysics,
    TissueManipulationPhysics
)


class DEXBlackDROPSWhiteBox(DEXBlackDROPS):
    """
    Enhanced DEX-BlackDROPS with Half White Box physics integration.
    
    Combines:
    - DEX: Demonstration-guided exploration
    - BlackDROPS: Uncertainty-based exploration
    - WhiteBox: Physics constraints and guidance
    """
    
    def __init__(self, env_params, sampler, agent_cfg):
        super().__init__(env_params, sampler, agent_cfg)
        
        # White box physics configuration
        self.whitebox_cfg = agent_cfg.get('whitebox', AttrDict())
        self.use_whitebox = self.whitebox_cfg.get('enabled', True)
        
        # Initialize physics guidance
        if self.use_whitebox:
            # Extract workspace limits from environment params or config
            # Try to get from env_params first, then config, then use default
            default_workspace = np.array([[0.50, 0.60], [-0.05, 0.05], [0.675, 0.745]])
            
            # Check if workspace limits are in env_params (from environment)
            if hasattr(env_params, 'workspace_limits') and env_params.workspace_limits is not None:
                workspace_limits = np.array(env_params.workspace_limits)
            elif 'workspace_limits' in env_params and env_params['workspace_limits'] is not None:
                workspace_limits = np.array(env_params['workspace_limits'])
            elif hasattr(self.whitebox_cfg, 'workspace_limits') and self.whitebox_cfg.workspace_limits is not None:
                workspace_limits = np.array(self.whitebox_cfg.workspace_limits)
            elif 'workspace_limits' in self.whitebox_cfg and self.whitebox_cfg['workspace_limits'] is not None:
                workspace_limits = np.array(self.whitebox_cfg['workspace_limits'])
            else:
                workspace_limits = default_workspace
            
            self.physics_guidance = PhysicsGuidance(
                workspace_limits=workspace_limits,
                action_dim=self.dima,
                config=self.whitebox_cfg
            )
            
            # Initialize task-specific physics handler
            # Get task name from agent_cfg or try to infer from config
            task_name = ''
            if hasattr(agent_cfg, 'task_name') and agent_cfg.task_name:
                task_name = str(agent_cfg.task_name).lower()
            elif 'task_name' in agent_cfg and agent_cfg['task_name']:
                task_name = str(agent_cfg['task_name']).lower()
            
            task_physics_cfg = AttrDict()
            if hasattr(self.whitebox_cfg, 'task_physics'):
                task_physics_cfg = self.whitebox_cfg.task_physics
            elif 'task_physics' in self.whitebox_cfg:
                task_physics_cfg = AttrDict(self.whitebox_cfg['task_physics'])
            
            if 'needle' in task_name and 'pick' in task_name:
                self.task_physics = NeedlePickPhysics(task_physics_cfg.get('needle_pick', {}))
            elif 'peg' in task_name and 'transfer' in task_name:
                self.task_physics = PegTransferPhysics(task_physics_cfg.get('peg_transfer', {}))
            elif 'gauze' in task_name or 'tissue' in task_name or 'regrasp' in task_name:
                self.task_physics = TissueManipulationPhysics(task_physics_cfg.get('tissue_manipulation', {}))
            else:
                # Default: no task-specific physics
                self.task_physics = None
        else:
            self.physics_guidance = None
            self.task_physics = None
        
        # Statistics
        self.whitebox_stats = {
            'n_physics_validated': 0,
            'n_physics_corrected': 0,
            'n_task_validated': 0,
            'n_task_corrected': 0
        }
    
    def get_action(self, state, noise=False):
        """Override to apply physics constraints to actions."""
        action = super().get_action(state, noise)
        
        if self.use_whitebox and self.physics_guidance is not None:
            # Convert state dict to numpy array for physics validation
            if isinstance(state, dict):
                # Extract observation and goal
                obs = state.get('observation', np.array([]))
                goal = state.get('desired_goal', np.array([]))
                # Combine for physics validation (use observation as primary)
                state_array = obs if len(obs) > 0 else goal
            else:
                state_array = state
            
            # Validate and correct action
            if len(state_array) > 0:
                is_valid, corrected_action, violation_info = self.physics_guidance.validate_action(
                    state_array, action
                )
                
                # Apply task-specific physics if available
                if self.task_physics is not None:
                    task_valid, task_corrected, task_info = self.task_physics.validate_task_action(
                        state_array, corrected_action, goal if isinstance(state, dict) else None
                    )
                    if not task_valid:
                        corrected_action = task_corrected
                        self.whitebox_stats['n_task_corrected'] += 1
                    self.whitebox_stats['n_task_validated'] += 1
                
                if not is_valid:
                    action = corrected_action
                    self.whitebox_stats['n_physics_corrected'] += 1
                
                self.whitebox_stats['n_physics_validated'] += 1
        
        return action
    
    def update_critic(self, obs, action, reward, next_obs, next_obs_demo, next_action_demo):
        """Override to add physics guidance bonus to Q-values."""
        metrics = super().update_critic(obs, action, reward, next_obs, next_obs_demo, next_action_demo)
        
        if self.use_whitebox and self.physics_guidance is not None:
            # Update physics guidance with current update count
            self.physics_guidance.set_update_count(self.n_uncertainty_updates)
            
            # Add physics guidance bonus to target Q (this is done in the parent's update_critic)
            # We can add additional physics-based metrics here
            physics_stats = self.physics_guidance.get_stats()
            metrics['physics_constraint_rate'] = physics_stats.get('constraint_rate', 0.0)
            metrics['physics_workspace_violations'] = physics_stats.get('workspace_violation_rate', 0.0)
        
        return metrics
    
    def update_actor(self, obs, obs_demo, action_demo):
        """Override to add physics constraint penalties to actor loss."""
        action_out = self.actor(obs)
        Q_out = self.critic(obs, action_out)

        topk_actions = self.compute_propagated_actions(obs, obs_demo, action_demo)
        act_dist = self.norm_dist(action_out, topk_actions)
        
        # Base actor loss
        actor_loss = -(Q_out + self._current_aux_weight() * act_dist).mean()
        actor_loss += action_out.pow(2).mean()

        # Add uncertainty regularization (from BlackDROPS)
        if self.use_uncertainty:
            w = self._current_uncertainty_weight()
            if w > 0.0:
                uncertainty = self._estimate_uncertainty(obs)
                uncertain_mask = uncertainty > self.uncertainty_threshold
                if uncertain_mask.any():
                    reg = (action_out[uncertain_mask] ** 2).mean() * (0.5 * w)
                    actor_loss += reg
        
        # Add physics constraint penalties
        if self.use_whitebox and self.physics_guidance is not None:
            self.physics_guidance.set_update_count(self.n_uncertainty_updates)
            
            # Convert to numpy for physics validation
            obs_np = obs.detach().cpu().numpy()
            action_np = action_out.detach().cpu().numpy()
            
            physics_penalty = 0.0
            for i in range(len(action_np)):
                _, _, violation_info = self.physics_guidance.validate_action(obs_np[i], action_np[i])
                
                # Add task-specific validation
                if self.task_physics is not None:
                    _, _, task_info = self.task_physics.validate_task_action(
                        obs_np[i], action_np[i],
                        obs_demo[i].detach().cpu().numpy() if obs_demo is not None else None
                    )
                    violation_info.update(task_info)
                
                # Compute penalty
                penalty = self.physics_guidance.compute_physics_penalty(violation_info)
                if self.task_physics is not None:
                    penalty += self.task_physics.get_task_penalty(violation_info)
                
                physics_penalty += penalty
            
            physics_penalty = physics_penalty / len(action_np)
            physics_weight = self.physics_guidance._current_physics_weight()
            actor_loss += physics_penalty * physics_weight * 0.1  # Scale penalty

        # Optimize actor
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        metrics = AttrDict(
            actor_loss=actor_loss.item(),
            act_dist=act_dist.mean().item()
        )
        
        if self.use_uncertainty:
            uncertainty = self._estimate_uncertainty(obs)
            metrics['uncertainty_score'] = uncertainty.mean().item()
            metrics['max_uncertainty'] = uncertainty.max().item()
        
        if self.use_whitebox and self.physics_guidance is not None:
            metrics['physics_penalty'] = physics_penalty if 'physics_penalty' in locals() else 0.0
        
        return metrics
    
    def update(self, replay_buffer, demo_buffer):
        """Override to update physics guidance statistics."""
        metrics = super().update(replay_buffer, demo_buffer)
        
        # Add whitebox statistics to metrics
        if self.use_whitebox:
            metrics['whitebox_physics_validated'] = self.whitebox_stats['n_physics_validated']
            metrics['whitebox_physics_corrected'] = self.whitebox_stats['n_physics_corrected']
            if self.task_physics is not None:
                metrics['whitebox_task_validated'] = self.whitebox_stats['n_task_validated']
                metrics['whitebox_task_corrected'] = self.whitebox_stats['n_task_corrected']
        
        return metrics
    
    def reset_whitebox_stats(self):
        """Reset whitebox statistics."""
        self.whitebox_stats = {
            'n_physics_validated': 0,
            'n_physics_corrected': 0,
            'n_task_validated': 0,
            'n_task_corrected': 0
        }
        if self.physics_guidance is not None:
            self.physics_guidance.reset_stats()

