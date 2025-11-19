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
        
        # Phased training configuration
        self.phased_training = self.whitebox_cfg.get('phased_training', AttrDict())
        self.use_phased_training = self.phased_training.get('enabled', False)
        
        # Initialize fallback attributes (always available, even if phased training is disabled)
        self.fallback_triggered = False  # Whether fallback has been triggered
        self.baseline_sr = None  # SR at end of Phase 1 (episode 750)
        self.eval_sr_history = []  # Track recent eval SRs for drop detection
        self.current_episode = 0  # Will be updated during training (always available)
        self.fallback_enabled = False  # Fallback disabled by default if phased training is off
        self.fallback_threshold = 0.05  # Default 5% drop threshold
        
        if self.use_phased_training:
            self.phase1_end_episode = self.phased_training.get('phase1_end_episode', 750)  # Episodes 0-750: DEX+BlackDROPS only
            self.phase2_end_episode = self.phased_training.get('phase2_end_episode', 1100)  # Episodes 750-1100: Gradual transition (extended)
            self.phase3_end_episode = self.phased_training.get('phase3_end_episode', 1500)  # Episodes 1100-1500: Refinement
            
            # Performance gating for transition
            self.transition_sr_threshold = self.phased_training.get('transition_sr_threshold', 0.75)  # Only start transition if SR > 75%
            self.extend_phase1_if_below_sr = self.phased_training.get('extend_phase1_if_below_sr', True)
            self.max_phase1_extension = self.phased_training.get('max_phase1_extension', 250)
            self.phase1_extended = False  # Track if Phase 1 was extended
            self.actual_phase1_end = self.phase1_end_episode  # Actual end of Phase 1 (may be extended)
            
            # Fallback mechanism: Track performance for DEX-only fallback
            self.fallback_enabled = self.phased_training.get('fallback_enabled', True)
            self.fallback_threshold = self.phased_training.get('fallback_threshold', 0.03)  # 3% drop threshold (lowered)
        
        # Soft correction configuration (always available)
        self.soft_correction_enabled = self.whitebox_cfg.get('soft_correction_enabled', True)
        self.blend_factor = self.whitebox_cfg.get('blend_factor', 0.18)  # 18% correction, 82% original (reduced for stability)
    
    def set_current_episode(self, episode):
        """Update current episode number for phased training."""
        self.current_episode = episode
    
    def _should_use_whitebox(self):
        """Check if WhiteBox should be enabled based on current phase, performance gating, and fallback status."""
        # If fallback triggered, disable WhiteBox (DEX-only mode)
        if hasattr(self, 'fallback_triggered') and self.fallback_triggered:
            return False
        
        if not self.use_phased_training:
            return self.use_whitebox
        
        # Use actual Phase 1 end (may be extended)
        phase1_end = self.actual_phase1_end if hasattr(self, 'actual_phase1_end') else self.phase1_end_episode
        
        # Phase 1 (0-phase1_end): Disable WhiteBox (pure exploration)
        if self.current_episode < phase1_end:
            return False
        
        # Performance gating: Only start transition if SR > threshold
        if hasattr(self, 'transition_sr_threshold') and hasattr(self, 'last_eval_sr'):
            if self.last_eval_sr < self.transition_sr_threshold:
                # Delay transition if SR is below threshold
                return False
        
        # Phase 2 (gradual transition): Gradual activation over extended period
        transition_episodes = self.phase2_end_episode - phase1_end  # 350 episodes (extended)
        if self.current_episode < self.phase2_end_episode:
            transition_progress = (self.current_episode - phase1_end) / transition_episodes
            # Gradually enable WhiteBox (0% -> 100% over transition period)
            # Return activation percentage for gradual blending
            return transition_progress  # Returns 0.0 to 1.0
        
        # Phase 3+ (1100+): Fully enabled
        return True
    
    def _should_use_uncertainty(self):
        """Check if uncertainty exploration should be enabled based on current phase, performance gating, and fallback status."""
        # If fallback triggered, disable uncertainty (DEX-only mode)
        if hasattr(self, 'fallback_triggered') and self.fallback_triggered:
            return False
        
        if not self.use_phased_training:
            return self.use_uncertainty
        
        # Use actual Phase 1 end (may be extended)
        phase1_end = self.actual_phase1_end if hasattr(self, 'actual_phase1_end') else self.phase1_end_episode
        
        # Phase 1 (0-phase1_end): Enable uncertainty (full exploration)
        if self.current_episode < phase1_end:
            return True
        
        # Performance gating: Keep uncertainty enabled if SR is below threshold
        if hasattr(self, 'transition_sr_threshold') and hasattr(self, 'last_eval_sr'):
            if self.last_eval_sr < self.transition_sr_threshold:
                # Keep exploration if SR is below threshold
                return True
        
        # Phase 2 (gradual transition): Gradual reduction over extended period
        transition_episodes = self.phase2_end_episode - phase1_end  # 350 episodes (extended)
        if self.current_episode < self.phase2_end_episode:
            transition_progress = (self.current_episode - phase1_end) / transition_episodes
            # Gradually reduce uncertainty (100% -> 0% over transition period)
            return 1.0 - transition_progress  # Returns 1.0 to 0.0
        
        # Phase 3+ (1100+): Disable uncertainty (pure exploitation with WhiteBox)
        return False
    
    def update_eval_success_rate(self, eval_sr):
        """Override to update physics guidance with evaluation SR for adaptive weight and fallback detection."""
        # Call parent method first
        super().update_eval_success_rate(eval_sr)
        
        # Update physics guidance for adaptive weight
        if self.use_whitebox and self.physics_guidance is not None:
            self.physics_guidance.set_eval_sr(eval_sr)
        
        # Fallback mechanism: Track performance and detect drops
        if self.use_phased_training and self.fallback_enabled and not self.fallback_triggered:
            # Use actual Phase 1 end (may be extended)
            phase1_end = self.actual_phase1_end if hasattr(self, 'actual_phase1_end') else self.phase1_end_episode
            
            # Adaptive Phase 1 extension: Extend Phase 1 if SR < threshold at episode 750
            if (self.extend_phase1_if_below_sr and 
                self.current_episode >= self.phase1_end_episode and 
                self.current_episode < self.phase1_end_episode + self.max_phase1_extension and
                not self.phase1_extended):
                if eval_sr < self.transition_sr_threshold:
                    # Extend Phase 1
                    extension = min(self.max_phase1_extension, 
                                   int((self.transition_sr_threshold - eval_sr) * 1000))  # Extend based on gap
                    self.actual_phase1_end = self.phase1_end_episode + extension
                    self.phase1_extended = True
                    print(f"[Phase1] Extending Phase 1: SR {eval_sr:.2%} < threshold {self.transition_sr_threshold:.2%}")
                    print(f"[Phase1] Phase 1 extended to episode {self.actual_phase1_end}")
                else:
                    # SR is good, use normal Phase 1 end
                    self.actual_phase1_end = self.phase1_end_episode
            
            # Store baseline SR at end of Phase 1 (actual end)
            if self.current_episode >= phase1_end and self.baseline_sr is None:
                self.baseline_sr = eval_sr
                print(f"[Fallback] Baseline SR set to {self.baseline_sr:.2%} at episode {self.current_episode}")
            
            # Monitor during transition period and Phase 3
            if (phase1_end <= self.current_episode < self.phase3_end_episode and 
                self.baseline_sr is not None):
                # Track eval SR history
                self.eval_sr_history.append(eval_sr)
                if len(self.eval_sr_history) > 5:
                    self.eval_sr_history.pop(0)
                
                # Check for performance drop (improved detection)
                if eval_sr < (self.baseline_sr - self.fallback_threshold):
                    print(f"[Fallback] Performance drop detected: SR {eval_sr:.2%} < baseline {self.baseline_sr:.2%} - {self.fallback_threshold:.2%}")
                    self.fallback_triggered = True
                    print(f"[Fallback] FALLBACK TO DEX-ONLY MODE: Disabling BlackDROPS and WhiteBox")
                # Check for consecutive drops
                elif len(self.eval_sr_history) >= 2:
                    recent_drop = self.eval_sr_history[-2] - self.eval_sr_history[-1]
                    if recent_drop > self.fallback_threshold:
                        print(f"[Fallback] Consecutive drop detected: {recent_drop:.2%} > threshold {self.fallback_threshold:.2%}")
                        self.fallback_triggered = True
                        print(f"[Fallback] FALLBACK TO DEX-ONLY MODE: Disabling BlackDROPS and WhiteBox")
    
    def get_action(self, state, noise=False):
        """Override to apply physics constraints to actions with gradual activation and soft correction."""
        # Check if uncertainty should be used (for phased training)
        if self.use_phased_training:
            # Temporarily override uncertainty setting for this action
            original_use_uncertainty = self.use_uncertainty
            uncertainty_activation = self._should_use_uncertainty()
            # Handle gradual uncertainty reduction (returns float 0.0-1.0 during transition)
            if isinstance(uncertainty_activation, (int, float)) and uncertainty_activation < 1.0:
                # Scale uncertainty weight during transition
                if uncertainty_activation > 0:
                    self.use_uncertainty = True
                    # Store original weight to scale it (unc_cfg.max_weight is the actual attribute)
                    if not hasattr(self, '_original_uncertainty_max_weight'):
                        self._original_uncertainty_max_weight = self.unc_cfg.max_weight
                    # Temporarily scale uncertainty weight for gradual reduction
                    self.unc_cfg.max_weight = self._original_uncertainty_max_weight * uncertainty_activation
                else:
                    self.use_uncertainty = False
            else:
                self.use_uncertainty = bool(uncertainty_activation)
        
        action = super().get_action(state, noise)
        
        # Restore original uncertainty setting and weight
        if self.use_phased_training:
            self.use_uncertainty = original_use_uncertainty
            if hasattr(self, '_original_uncertainty_max_weight'):
                self.unc_cfg.max_weight = self._original_uncertainty_max_weight
        
        # Check if WhiteBox should be used (for phased training)
        whitebox_activation = self._should_use_whitebox()
        # Check if WhiteBox is enabled (handles both bool and float activation values)
        # whitebox_activation can be: False, True, or float (0.0-1.0) during gradual activation
        # In Python, 0.0 is falsy, so this check works for all cases
        if whitebox_activation and self.physics_guidance is not None:
            # Convert state dict to numpy array for physics validation
            if isinstance(state, dict):
                # Extract observation and goal
                obs = state.get('observation', np.array([]))
                goal = state.get('desired_goal', np.array([]))
                # Combine for physics validation (use observation as primary)
                state_array = obs if len(obs) > 0 else goal
            else:
                state_array = state
            
            # Validate and correct action (only if enabled and state is valid)
            if len(state_array) > 0 and not np.allclose(state_array, 0, atol=1e-6):
                try:
                    is_valid, corrected_action, violation_info = self.physics_guidance.validate_action(
                        state_array, action
                    )
                    
                    # Apply task-specific physics if available and enabled
                    if self.task_physics is not None and self.task_physics.enabled:
                        try:
                            task_valid, task_corrected, task_info = self.task_physics.validate_task_action(
                                state_array, corrected_action, goal if isinstance(state, dict) else None
                            )
                            # Only apply task correction if it's a significant violation
                            # (be lenient - allow most actions through)
                            if not task_valid and task_info.get('force_violation', False):
                                # Only correct force violations (safety critical)
                                corrected_action = task_corrected
                                self.whitebox_stats['n_task_corrected'] += 1
                            self.whitebox_stats['n_task_validated'] += 1
                        except Exception as e:
                            # If task physics fails, skip it (lenient)
                            pass
                    
                    # Soft correction: Apply to ALL components with gradual blending
                    if not is_valid and violation_info.get('constraint_violation', False):
                        # Only correct if it's a real violation (not just a warning)
                        if violation_info.get('workspace_violation', False) and \
                           np.any(np.abs(corrected_action[:3] - action[:3]) > 0.01):
                            
                            # Soft correction: Blend original and corrected actions
                            if self.soft_correction_enabled:
                                # Get blend factor (25% correction by default, scaled by activation)
                                if isinstance(whitebox_activation, (int, float)) and whitebox_activation < 1.0:
                                    # During gradual activation, scale blend factor
                                    current_blend = self.blend_factor * whitebox_activation
                                else:
                                    current_blend = self.blend_factor
                                
                                # Soft blend ALL components: position, orientation, gripper
                                action = (1.0 - current_blend) * action + current_blend * corrected_action
                            else:
                                # Hard correction (fallback)
                                action = corrected_action
                            
                            self.whitebox_stats['n_physics_corrected'] += 1
                    
                    self.whitebox_stats['n_physics_validated'] += 1
                except Exception as e:
                    # If physics validation fails, allow action through (fail-safe)
                    # This prevents physics from breaking learning
                    pass
        
        return action
    
    def update_critic(self, obs, action, reward, next_obs, next_obs_demo, next_action_demo):
        """Override to add physics guidance bonus to Q-values and gradient clipping for stability."""
        # Check if uncertainty should be used (for phased training)
        if self.use_phased_training:
            original_use_uncertainty = self.use_uncertainty
            self.use_uncertainty = self._should_use_uncertainty()
        
        # Call parent update_critic (gradient clipping is already added in parent)
        metrics = super().update_critic(obs, action, reward, next_obs, next_obs_demo, next_action_demo)
        
        # Restore original uncertainty setting
        if self.use_phased_training:
            self.use_uncertainty = original_use_uncertainty
        
        # Use phased WhiteBox setting
        if self._should_use_whitebox() and self.physics_guidance is not None:
            # Update physics guidance with current update count
            self.physics_guidance.set_update_count(self.n_uncertainty_updates)
        
        return metrics
    
    def update_actor(self, obs, obs_demo, action_demo):
        """Override to add physics constraint penalties to actor loss."""
        # Check if uncertainty should be used (for phased training)
        if self.use_phased_training:
            original_use_uncertainty = self.use_uncertainty
            self.use_uncertainty = self._should_use_uncertainty()
        
        action_out = self.actor(obs)
        # Handle both single and double critic
        if hasattr(self.critic, 'q'):
            Q_out = self.critic.q(obs, action_out)
        else:
            Q_out = self.critic(obs, action_out)
            # If DoubleCritic returns tuple, take minimum
            if isinstance(Q_out, tuple):
                Q_out = torch.min(Q_out[0], Q_out[1])

        topk_actions = self.compute_propagated_actions(obs, obs_demo, action_demo)
        act_dist = self.norm_dist(action_out, topk_actions)
        
        # Base actor loss
        actor_loss = -(Q_out + self._current_aux_weight() * act_dist).mean()
        actor_loss += action_out.pow(2).mean()

        # Add uncertainty regularization (from BlackDROPS)
        # Use phased uncertainty setting
        if self.use_uncertainty:
            w = self._current_uncertainty_weight()
            if w > 0.0:
                uncertainty = self._estimate_uncertainty(obs)
                uncertain_mask = uncertainty > self.uncertainty_threshold
                if uncertain_mask.any():
                    reg = (action_out[uncertain_mask] ** 2).mean() * (0.5 * w)
                    actor_loss += reg
        
        # Restore original uncertainty setting
        if self.use_phased_training:
            self.use_uncertainty = original_use_uncertainty
        
        # Add physics constraint penalties (REDUCED - only for severe violations)
        # Use phased WhiteBox setting
        if self._should_use_whitebox() and self.physics_guidance is not None:
            self.physics_guidance.set_update_count(self.n_uncertainty_updates)
            
            # Convert to numpy for physics validation
            obs_np = obs.detach().cpu().numpy()
            action_np = action_out.detach().cpu().numpy()
            
            physics_penalty = 0.0
            try:
                for i in range(len(action_np)):
                    _, _, violation_info = self.physics_guidance.validate_action(obs_np[i], action_np[i])
                    
                    # Only penalize severe violations (be lenient)
                    if violation_info.get('constraint_violation', False):
                        # Add task-specific validation (only if enabled)
                        if self.task_physics is not None and self.task_physics.enabled:
                            try:
                                _, _, task_info = self.task_physics.validate_task_action(
                                    obs_np[i], action_np[i],
                                    obs_demo[i].detach().cpu().numpy() if obs_demo is not None else None
                                )
                                violation_info.update(task_info)
                            except:
                                pass
                        
                        # Only compute penalty for severe violations
                        # (workspace violations > 0.02m, force violations)
                        if violation_info.get('workspace_violation', False):
                            # Check if violation is severe
                            next_pos = obs_np[i][:3] + action_np[i][:3]
                            distance_out = np.maximum(
                                np.maximum(0, self.physics_guidance.kinematics.workspace_limits[:, 0] - next_pos),
                                np.maximum(0, next_pos - self.physics_guidance.kinematics.workspace_limits[:, 1])
                            )
                            if np.any(distance_out > 0.02):  # Only penalize if > 2cm out
                                penalty = self.physics_guidance.compute_physics_penalty(violation_info) * 0.1  # Reduced
                                if self.task_physics is not None and self.task_physics.enabled:
                                    penalty += self.task_physics.get_task_penalty(violation_info) * 0.1  # Reduced
                                physics_penalty += penalty
            except Exception:
                # If physics validation fails, skip penalty (fail-safe)
                pass
            
            if physics_penalty > 0:
                physics_penalty = physics_penalty / len(action_np)
                physics_weight = self.physics_guidance._current_physics_weight()
                # Smooth penalty application for stable learning
                # Use exponential moving average to smooth penalty impact
                if not hasattr(self, '_penalty_ema'):
                    self._penalty_ema = 0.0
                self._penalty_ema = 0.9 * self._penalty_ema + 0.1 * physics_penalty
                # Reduced penalty impact for better learning (physics should guide, not penalize heavily)
                actor_loss += self._penalty_ema * physics_weight * 0.003  # Very small scale to guide without breaking learning

        # Optimize actor with gradient clipping for stability
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        # Clip gradients for stability and steady learning
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=1.0)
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

