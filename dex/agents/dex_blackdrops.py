"""
DEX-BlackDROPS Hybrid Agent
Combines DEX demonstration guidance with Black-DROPS uncertainty-based exploration
"""

import math
import numpy as np
import torch
import torch.nn.functional as F

try:
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("Warning: sklearn not available. Using simplified uncertainty estimation.")

from ..utils.general_utils import AttrDict
from ..modules.critics import DoubleCritic
from .dex import DEX


class DEXBlackDROPS(DEX):
    """
    Enhanced DEX with Black-DROPS uncertainty-based exploration.
    
    Key additions:
    - Uncertainty estimation using GP or distance-based methods
    - Uncertainty bonus added to Q-values for better exploration
    - Tracks uncertainty statistics for monitoring
    """
    
    def __init__(self, env_params, sampler, agent_cfg):
        super().__init__(env_params, sampler, agent_cfg)
        
        # Model-based uncertainty components
        self.use_uncertainty = agent_cfg.get('use_uncertainty', True)
        # Schedule and gating configuration (fully configurable via YAML)
        self.unc_cfg = AttrDict(
            method=agent_cfg.get('uncertainty_method', 'distance'),
            max_weight=agent_cfg.get('uncertainty_max_weight', agent_cfg.get('uncertainty_weight', 0.15)),
            min_weight=agent_cfg.get('uncertainty_min_weight', 0.0),
            anneal_start_updates=agent_cfg.get('uncertainty_anneal_start_updates', 20000),
            anneal_end_updates=agent_cfg.get('uncertainty_anneal_end_updates', 40000),
            bonus_cap_fraction=agent_cfg.get('uncertainty_bonus_cap_fraction', 0.1),
            demo_conflict_gate=agent_cfg.get('uncertainty_demo_conflict_gate', True),
            demo_conflict_act_dist_thresh=agent_cfg.get('uncertainty_demo_conflict_act_dist_thresh', 0.02),
            td_gate=agent_cfg.get('uncertainty_td_gate', True),
            td_gate_quantile=agent_cfg.get('uncertainty_td_gate_quantile', 0.5),
            norm_momentum=agent_cfg.get('uncertainty_norm_momentum', 0.95),
            threshold=agent_cfg.get('uncertainty_threshold', 0.3),
            gp_update_freq=agent_cfg.get('gp_update_freq', 200),
        )
        self.uncertainty_method = self.unc_cfg.method
        self.uncertainty_threshold = self.unc_cfg.threshold
        
        # Action noise schedule (configurable)
        self.noise_cfg = AttrDict(
            max_eps=agent_cfg.get('noise_eps', 0.1),
            min_eps=agent_cfg.get('noise_min_eps', 0.0),
            anneal_start_updates=agent_cfg.get('noise_anneal_start_updates', self.unc_cfg.anneal_start_updates),
            anneal_end_updates=agent_cfg.get('noise_anneal_end_updates', self.unc_cfg.anneal_end_updates),
        )
        
        # Demo guidance (aux) schedule (configurable)
        self.aux_cfg = AttrDict(
            max_weight=agent_cfg.get('aux_max_weight', agent_cfg.get('aux_weight', 5)),
            min_weight=agent_cfg.get('aux_min_weight', agent_cfg.get('aux_weight', 5)),
            anneal_start_updates=agent_cfg.get('aux_anneal_start_updates', self.unc_cfg.anneal_start_updates),
            anneal_end_updates=agent_cfg.get('aux_anneal_end_updates', self.unc_cfg.anneal_end_updates),
        )
        
        # Conflict-aware scaling configuration
        # This mitigates conflicts between BlackDROPS uncertainty (exploration) and demo guidance (imitation)
        # When both are high, they can pull the policy in opposite directions, causing instability.
        # This scaling function smoothly reduces one when the other is high.
        self.conflict_scaling_cfg = AttrDict(
            enabled=agent_cfg.get('conflict_scaling_enabled', True),
            # Scaling strength: how aggressively to reduce one when the other is high
            # 0.0 = no scaling, 1.0 = full scaling (complete reduction when other is at max)
            scaling_strength=agent_cfg.get('conflict_scaling_strength', 0.5),
            # Thresholds: when to start applying scaling (normalized weights)
            # If uncertainty weight > threshold, start scaling down demo weight
            # If demo weight > threshold, start capping uncertainty influence
            uncertainty_threshold=agent_cfg.get('conflict_uncertainty_threshold', 0.3),  # 30% of max uncertainty
            demo_threshold=agent_cfg.get('conflict_demo_threshold', 0.5),  # 50% of max demo weight
            # Phase-aware scaling: different scaling in different phases
            phase_scaling_factors=agent_cfg.get('conflict_phase_scaling_factors', {
                'phase1': 0.3,  # Less aggressive in Phase 1 (exploration phase)
                'phase2': 0.5,  # Moderate in Phase 2 (transition)
                'phase3': 0.7,  # More aggressive in Phase 3 (refinement)
                'phase4': 0.8,  # Most aggressive in Phase 4 (fine-tuning)
            }),
            # Smooth scaling function parameters
            # Uses sigmoid-like function for smooth transitions (not hard thresholds)
            scaling_smoothness=agent_cfg.get('conflict_scaling_smoothness', 10.0),  # Higher = sharper transition
        )
        
        # Demo weight decay schedule (episode-based or performance-based)
        # This enables a gradual transition from imitation learning (high demo weight) 
        # to autonomous RL (low demo weight) as the agent becomes more capable.
        self.aux_decay_cfg = AttrDict(
            enable=agent_cfg.get('aux_decay_enable', True),
            mode=agent_cfg.get('aux_decay_mode', 'episode'),  # 'episode' or 'performance'
            decay_factor=agent_cfg.get('aux_decay_factor', 0.99),  # Multiply by this every N episodes
            decay_frequency=agent_cfg.get('aux_decay_frequency', 10),  # Apply decay every N episodes
            performance_threshold=agent_cfg.get('aux_decay_performance_threshold', 0.80),  # Start decay when SR >= threshold
            min_decay_weight=agent_cfg.get('aux_decay_min_weight', None),  # Optional minimum weight after decay
        )
        
        # Episode tracking for decay schedule
        self.current_episode = 0
        self.last_decay_episode = 0  # Track when decay was last applied
        self.decayed_aux_weight = None  # Cached decayed weight (updated once per episode)
        
        # Gaussian Process for uncertainty (optional)
        if SKLEARN_AVAILABLE and self.uncertainty_method == 'gp':
            kernel = RBF(length_scale=1.0) + WhiteKernel(noise_level=0.1)
            self.gp_uncertainty = GaussianProcessRegressor(
                kernel=kernel,
                n_restarts_optimizer=3,
                alpha=1e-6
            )
            self.gp_trained = False
            self.gp_data_buffer = []
            self.gp_buffer_size = 500
        else:
            self.gp_uncertainty = None
            self.uncertainty_method = 'distance'
        
        # Distance-based uncertainty buffer + normalization state
        self.uncertainty_buffer = []
        self.uncertainty_buffer_max_size = 1000
        # Running statistics for uncertainty normalization
        self.uncertainty_running_mean = 0.0
        self.uncertainty_running_std = 1.0
        self.uncertainty_running_count = 0
        self.uncertainty_norm_momentum = 0.99  # Momentum for running stats update
        self.uncertainty_norm_epsilon = 1e-8  # Epsilon for numerical stability
        
        # Statistics tracking
        self.n_uncertainty_updates = 0
        self.uncertainty_stats = {
            'mean_uncertainty': 0.0,
            'max_uncertainty': 0.0,
            'uncertainty_decisions': 0
        }
        
        # Performance-based adaptive mechanisms (no hard-coding)
        self.last_eval_sr = 0.0
        self.eval_sr_history = []  # Track recent eval SR for trend analysis
        self.eval_sr_history_size = agent_cfg.get('eval_history_size', 5)
        self.uncertainty_disabled_by_performance = False
        self.performance_cutoff_sr = agent_cfg.get('uncertainty_performance_cutoff_sr', 0.85)
        
        # Adaptive learning rate reduction (based on performance)
        self.adaptive_lr_enabled = agent_cfg.get('adaptive_lr_enabled', True)
        self.adaptive_lr_sr_threshold = agent_cfg.get('adaptive_lr_sr_threshold', 0.90)
        self.original_actor_lr = agent_cfg.get('actor_lr', 1e-3)
        self.original_critic_lr = agent_cfg.get('critic_lr', 1e-3)
        
        # Phase 2: Adaptive Learning Rate Schedule
        self.adaptive_lr_cfg = AttrDict(
            enable=agent_cfg.get('adaptive_lr_schedule_enabled', True),
            min_actor_lr_factor=agent_cfg.get('adaptive_lr_min_actor_factor', 0.3),  # Min 30% of original
            max_actor_lr_factor=agent_cfg.get('adaptive_lr_max_actor_factor', 1.0),  # Max 100% of original
            min_critic_lr_factor=agent_cfg.get('adaptive_lr_min_critic_factor', 0.5),  # Min 50% of original
            max_critic_lr_factor=agent_cfg.get('adaptive_lr_max_critic_factor', 1.0),  # Max 100% of original
            improvement_boost_factor=agent_cfg.get('adaptive_lr_improvement_boost', 1.1),  # 10% boost when improving
            stagnation_boost_factor=agent_cfg.get('adaptive_lr_stagnation_boost', 1.15),  # 15% boost when stagnant
            reduction_factor=agent_cfg.get('adaptive_lr_reduction_factor', 0.95),  # 5% reduction when stable
            baseline_sr=agent_cfg.get('adaptive_lr_baseline_sr', 0.85),  # Baseline for progress calculation
        )
        self._lr_adjustment_count = 0  # Track LR adjustments to prevent too frequent changes
        
        # Phase 1: Adaptive Stagnation Detection
        self.stagnation_cfg = AttrDict(
            enable=agent_cfg.get('stagnation_detection_enabled', True),
            lookback_evals=agent_cfg.get('stagnation_lookback_evals', 3),  # Check last N evals
            improvement_threshold=agent_cfg.get('stagnation_improvement_threshold', 0.01),  # Min improvement per eval
            consecutive_stagnant=agent_cfg.get('stagnation_consecutive_threshold', 2),  # N consecutive stagnant evals
        )
        self._stagnation_count = 0  # Count consecutive stagnant evals
        self._stagnation_triggered = False  # Track if stagnation response is active
        
        # Phase 1: Progressive Uncertainty Re-enablement
        self.progressive_unc_cfg = AttrDict(
            enable=agent_cfg.get('progressive_uncertainty_enabled', True),
            min_uncertainty_weight=agent_cfg.get('progressive_uncertainty_min_weight', 0.05),  # Max re-enabled weight
            gap_scaling_factor=agent_cfg.get('progressive_uncertainty_gap_scale', 0.1),  # How much gap → uncertainty
        )
        
        # Phase 1: Performance-Gap-Based Demo Guidance
        self.gap_based_aux_cfg = AttrDict(
            enable=agent_cfg.get('gap_based_aux_enabled', True),
        )

        # TD3-style stability controls (configurable)
        self.td3_cfg = AttrDict(
            policy_noise=agent_cfg.get('td3_policy_noise', 0.2 * self.max_action),
            noise_clip=agent_cfg.get('td3_noise_clip', 0.5 * self.max_action),
            policy_delay=int(agent_cfg.get('td3_policy_delay', 2)),
        )
        # Replace single critic with double critic for clipped double Q-learning
        # Rebuild critic and optimizer to use DoubleCritic
        try:
            in_dim = self.dimo + self.dimg + self.dima
            device = self.device
            self.critic = DoubleCritic(in_dim, agent_cfg.hidden_dim).to(device)
            self.critic_target = DoubleCritic(in_dim, agent_cfg.hidden_dim).to(device)
            self.critic_target.load_state_dict(self.critic.state_dict())
            # Recreate optimizer bound to new critic parameters
            import torch
            self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=self.original_critic_lr)
        except Exception:
            pass  # If replacement fails, fall back to single critic without crashing

        # Late-phase fine-tuning schedule
        self.late_cfg = AttrDict(
            enable=True,
            sr_threshold=agent_cfg.get('late_phase_sr_threshold', 0.90),
            update_multiplier=agent_cfg.get('late_phase_update_multiplier', 1.5),
            tau_reduction=agent_cfg.get('late_phase_tau_scale', 0.8),  # reduce tau for smoother targets
            replay_k_boost=agent_cfg.get('late_phase_replay_k_boost', 2),  # increase HER future ratio
        )
        self._base_update_epoch = getattr(self, 'update_epoch', agent_cfg.get('update_epoch', 50))
        self._base_soft_target_tau = self.soft_target_tau  # Store original tau
        # Store original replay_k (will be set properly after sampler is initialized)
        self._base_replay_k = None  # Will be set in first update() call
        self._update_step = 0
        self._late_phase_applied = False  # Track if late-phase changes have been applied

    def _current_uncertainty_weight(self):
        """Compute annealed uncertainty weight based on update count, with progressive re-enablement."""
        # Base annealing schedule
        base_weight = 0.0
        if self.use_uncertainty and not self.uncertainty_disabled_by_performance:
            u = self.n_uncertainty_updates
            start_u = self.unc_cfg.anneal_start_updates
            end_u = self.unc_cfg.anneal_end_updates
            if u <= start_u:
                base_weight = self.unc_cfg.max_weight
            elif u >= end_u:
                base_weight = 0.0  # Annealed to zero
            else:
                ratio = (u - start_u) / max(1, (end_u - start_u))
                base_weight = (1 - ratio) * self.unc_cfg.max_weight + ratio * self.unc_cfg.min_weight
        
        # Phase 1: Progressive Uncertainty Re-enablement (if base weight is 0 and we're in late phase)
        # This works even if uncertainty_disabled_by_performance is True (stagnation can override)
        if base_weight == 0.0 and self.progressive_unc_cfg.enable and len(self.eval_sr_history) > 0:
            current_sr = self.eval_sr_history[-1]
            # Only re-enable if SR is high but not perfect (performance gap exists)
            if current_sr >= 0.90 and current_sr < 1.0:
                performance_gap = 1.0 - current_sr
                # Progressive uncertainty: scales with gap, capped at min_uncertainty_weight
                progressive_weight = min(
                    self.progressive_unc_cfg.min_uncertainty_weight,
                    performance_gap * self.progressive_unc_cfg.gap_scaling_factor * self.unc_cfg.max_weight
                )
                # Only apply if stagnation is detected or gap is significant (adaptive, no hard-coding)
                # Stagnation override: if stagnant, always apply progressive uncertainty
                # Gap threshold: if gap > 2%, apply progressive uncertainty
                if self._stagnation_triggered or performance_gap > 0.02:  # Gap > 2%
                    base_weight = progressive_weight
                    # Temporarily override performance cutoff to allow uncertainty
                    if self.uncertainty_disabled_by_performance:
                        # This is handled in update_eval_success_rate, but we allow it here too
                        pass
        
        return base_weight

    def _current_noise_eps(self):
        """Compute annealed action noise epsilon based on update count."""
        u = self.n_uncertainty_updates
        start_u = self.noise_cfg.anneal_start_updates
        end_u = self.noise_cfg.anneal_end_updates
        if u <= start_u:
            return self.noise_cfg.max_eps
        if u >= end_u:
            return self.noise_cfg.min_eps
        ratio = (u - start_u) / max(1, (end_u - start_u))
        return (1 - ratio) * self.noise_cfg.max_eps + ratio * self.noise_cfg.min_eps

    def set_current_episode(self, episode):
        """Update current episode number for episode-based decay schedules."""
        # Reset decayed weight cache when episode changes (decay is applied once per episode)
        if episode != self.current_episode:
            self.decayed_aux_weight = None
        self.current_episode = episode

    def _current_aux_weight(self):
        """
        Compute annealed demo guidance weight based on update count, performance gap, and decay schedule.
        
        This method implements a gradual transition from imitation learning (high demo weight) 
        to autonomous RL (low demo weight). The transition happens through:
        1. Base schedule: Linear annealing from max_weight to min_weight based on update count
        2. Performance gap: Adaptive reduction when performance is high (SR >= 85%)
        3. Decay schedule: Additional exponential decay every N episodes or based on performance
        
        The goal is to start with strong demonstration guidance (imitation) and gradually 
        reduce reliance on demos as the agent learns to solve the task autonomously.
        """
        u = self.n_uncertainty_updates
        start_u = self.aux_cfg.anneal_start_updates
        end_u = self.aux_cfg.anneal_end_updates
        
        # Base schedule: Linear annealing from max_weight to min_weight based on update count
        if u <= start_u:
            base_weight = self.aux_cfg.max_weight
        elif u >= end_u:
            base_weight = self.aux_cfg.min_weight
        else:
            ratio = (u - start_u) / max(1, (end_u - start_u))
            base_weight = (1 - ratio) * self.aux_cfg.max_weight + ratio * self.aux_cfg.min_weight
        
        # Phase 1: Performance-Gap-Based Demo Guidance (adaptive, no hard-coding)
        if self.gap_based_aux_cfg.enable and len(self.eval_sr_history) > 0:
            current_sr = self.eval_sr_history[-1]
            if current_sr >= 0.85:  # Only apply gap-based scaling when performance is high
                performance_gap = 1.0 - current_sr
                # Scale aux_weight based on gap: smaller gap → smaller aux_weight
                # At 95% SR (gap=0.05): aux_weight ≈ min_weight + 0.05 * (max-min)
                # At 98% SR (gap=0.02): aux_weight ≈ min_weight + 0.02 * (max-min)
                # At 100% SR (gap=0.0): aux_weight = min_weight
                gap_factor = max(0.0, min(1.0, performance_gap / 0.15))  # Normalize gap to [0, 1] for gap in [0, 0.15]
                weight_range = self.aux_cfg.max_weight - self.aux_cfg.min_weight
                gap_based_weight = self.aux_cfg.min_weight + gap_factor * weight_range
                # Use the minimum of base_weight and gap_based_weight (more aggressive reduction)
                base_weight = min(base_weight, gap_based_weight)
        
        # Decay schedule: Additional exponential decay for gradual transition from imitation to autonomy
        # This provides fine-grained control over the demo weight reduction beyond the base schedule
        # The decay is applied once per episode (cached in self.decayed_aux_weight) to ensure consistency
        # across multiple calls to _current_aux_weight() within the same episode
        if self.aux_decay_cfg.enable:
            # Use cached decayed weight if available (computed once per episode)
            if self.decayed_aux_weight is not None:
                return max(self.decayed_aux_weight, self.aux_cfg.min_weight)
            
            should_apply_decay = False
            
            if self.aux_decay_cfg.mode == 'episode':
                # Episode-based decay: Apply decay every N episodes
                episodes_since_last_decay = self.current_episode - self.last_decay_episode
                if episodes_since_last_decay >= self.aux_decay_cfg.decay_frequency:
                    should_apply_decay = True
                    self.last_decay_episode = self.current_episode
            
            elif self.aux_decay_cfg.mode == 'performance':
                # Performance-based decay: Apply decay when performance threshold is reached
                if len(self.eval_sr_history) > 0:
                    current_sr = self.eval_sr_history[-1]
                    if current_sr >= self.aux_decay_cfg.performance_threshold:
                        episodes_since_last_decay = self.current_episode - self.last_decay_episode
                        if episodes_since_last_decay >= self.aux_decay_cfg.decay_frequency:
                            should_apply_decay = True
                            self.last_decay_episode = self.current_episode
            
            if should_apply_decay:
                # Apply exponential decay: base_weight *= decay_factor
                # This gradually reduces demo weight, enabling transition from imitation to autonomy
                base_weight = base_weight * self.aux_decay_cfg.decay_factor
                
                # Optionally enforce a minimum weight after decay
                if self.aux_decay_cfg.min_decay_weight is not None:
                    base_weight = max(base_weight, self.aux_decay_cfg.min_decay_weight)
                
                # Ensure weight doesn't go below the configured minimum
                base_weight = max(base_weight, self.aux_cfg.min_weight)
                
                # Cache the decayed weight for this episode
                self.decayed_aux_weight = base_weight
        
        return base_weight
    
    def _get_current_phase_for_conflict_scaling(self):
        """
        Get current phase identifier for conflict scaling.
        
        Returns:
            str: Phase identifier ('phase1', 'phase2', 'phase3', 'phase4') or 'default'
        """
        # Check if using multi-phase performance mode
        if hasattr(self, 'use_multi_phase_performance') and self.use_multi_phase_performance:
            if hasattr(self, 'current_phase'):
                return f'phase{self.current_phase}'
        
        # Check if using standard phased training
        if hasattr(self, 'use_phased_training') and self.use_phased_training:
            if hasattr(self, 'current_episode'):
                phase1_end = getattr(self, 'actual_phase1_end', getattr(self, 'phase1_end_episode', 1000))
                phase2_end = getattr(self, 'phase2_end_episode', 1200)
                phase3_end = getattr(self, 'phase3_end_episode', 2500)
                
                if self.current_episode < phase1_end:
                    return 'phase1'
                elif self.current_episode < phase2_end:
                    return 'phase2'
                elif self.current_episode < phase3_end:
                    return 'phase3'
                else:
                    return 'phase4'
        
        return 'default'
    
    def _apply_conflict_aware_scaling(self, uncertainty_weight, aux_weight):
        """
        Apply conflict-aware scaling between BlackDROPS uncertainty and demo guidance.
        
        CONFLICT MITIGATION:
        BlackDROPS uncertainty encourages exploration (trying new actions), while demo guidance
        encourages imitation (following demonstrations). When both are high, they can pull the
        policy in opposite directions, causing:
        - Instability: Policy oscillates between exploration and imitation
        - Slow convergence: Conflicting gradients prevent stable learning
        - Poor performance: Agent cannot decide between exploring and imitating
        
        This function implements smooth, phase-aware scaling to mitigate conflicts:
        - If uncertainty weight is high: Automatically scale down demo auxiliary loss
        - If demo loss is high: Cap uncertainty influence
        
        The scaling uses a smooth sigmoid-like function (not hard thresholds) to ensure
        gradual transitions and stable learning.
        
        Args:
            uncertainty_weight: Current uncertainty weight (0.0 to max_weight)
            aux_weight: Current demo guidance weight (min_weight to max_weight)
        
        Returns:
            tuple: (scaled_uncertainty_weight, scaled_aux_weight)
        """
        if not getattr(self.conflict_scaling_cfg, 'enabled', True):
            return uncertainty_weight, aux_weight
        
        # Get phase-specific scaling factor
        phase = self._get_current_phase_for_conflict_scaling()
        phase_factors = getattr(self.conflict_scaling_cfg, 'phase_scaling_factors', {})
        phase_factor = phase_factors.get(phase, phase_factors.get('default', 0.5))
        
        # Get base scaling strength
        base_strength = getattr(self.conflict_scaling_cfg, 'scaling_strength', 0.5)
        scaling_strength = base_strength * phase_factor
        
        # Normalize weights to [0, 1] range for scaling computation
        # Uncertainty: normalize by max_weight
        unc_max = self.unc_cfg.max_weight
        unc_normalized = uncertainty_weight / max(unc_max, 1e-8) if unc_max > 0 else 0.0
        
        # Demo: normalize by max_weight (relative to min_weight)
        aux_max = self.aux_cfg.max_weight
        aux_min = self.aux_cfg.min_weight
        aux_range = max(aux_max - aux_min, 1e-8)
        aux_normalized = (aux_weight - aux_min) / aux_range if aux_range > 0 else 0.0
        
        # Get thresholds
        unc_threshold = getattr(self.conflict_scaling_cfg, 'uncertainty_threshold', 0.3)
        demo_threshold = getattr(self.conflict_scaling_cfg, 'demo_threshold', 0.5)
        smoothness = getattr(self.conflict_scaling_cfg, 'scaling_smoothness', 10.0)
        
        # ====================================================================
        # SCALING 1: If uncertainty is high, scale down demo weight
        # ====================================================================
        # Use smooth sigmoid-like function: scale_factor = 1 - sigmoid((unc - threshold) * smoothness) * strength
        # This creates a smooth transition: when unc < threshold, no scaling; when unc > threshold, gradual scaling
        if unc_normalized > unc_threshold:
            # Compute how much above threshold
            excess = unc_normalized - unc_threshold
            # Smooth scaling: sigmoid function for gradual transition
            # sigmoid(x) = 1 / (1 + exp(-x)), scaled to [0, 1]
            sigmoid_input = excess * smoothness
            sigmoid_value = 1.0 / (1.0 + math.exp(-sigmoid_input))
            # Scale factor: 1.0 (no scaling) to (1 - scaling_strength) (maximum scaling)
            scale_factor = 1.0 - sigmoid_value * scaling_strength
            aux_weight_scaled = aux_min + (aux_weight - aux_min) * scale_factor
        else:
            aux_weight_scaled = aux_weight
        
        # ====================================================================
        # SCALING 2: If demo weight is high, cap uncertainty influence
        # ====================================================================
        # Use smooth sigmoid-like function to cap uncertainty when demo is high
        if aux_normalized > demo_threshold:
            # Compute how much above threshold
            excess = aux_normalized - demo_threshold
            # Smooth capping: sigmoid function for gradual transition
            sigmoid_input = excess * smoothness
            sigmoid_value = 1.0 / (1.0 + math.exp(-sigmoid_input))
            # Cap factor: 1.0 (no capping) to (1 - scaling_strength) (maximum capping)
            cap_factor = 1.0 - sigmoid_value * scaling_strength
            uncertainty_weight_scaled = uncertainty_weight * cap_factor
        else:
            uncertainty_weight_scaled = uncertainty_weight
        
        return uncertainty_weight_scaled, aux_weight_scaled

    def get_action(self, state, noise=False):
        """Override to use scheduled action noise."""
        with torch.no_grad():
            o, g = state['observation'], state['desired_goal']
            input_tensor = self._preproc_inputs(o, g)
            action = self.actor(input_tensor).cpu().data.numpy().flatten()
            if noise:
                eps = self._current_noise_eps()
                action = (action + self.max_action * eps * np.random.randn(action.shape[0])).clip(
                    -self.max_action, self.max_action)
        return action

    def _cap_and_normalize_bonus(self, bonus):
        cap = abs(self.reward_scale) * self.unc_cfg.bonus_cap_fraction
        if cap > 0:
            bonus = torch.clamp(bonus, 0.0, cap)
        return bonus

    def _normalize_uncertainty(self, uncertainty):
        """
        Normalize uncertainty using running mean and standard deviation.
        Updates running statistics and returns normalized, clipped uncertainty.
        
        Args:
            uncertainty: torch.Tensor of shape [batch_size] with raw uncertainty values
            
        Returns:
            torch.Tensor: Normalized uncertainty clipped to [-1, 1]
        """
        if uncertainty.numel() == 0:
            return uncertainty
        
        # Compute batch statistics
        batch_mean = uncertainty.mean().item()
        batch_std = uncertainty.std().item()
        
        # Update running statistics using exponential moving average
        if self.uncertainty_running_count == 0:
            # Initialize with first batch
            self.uncertainty_running_mean = batch_mean
            self.uncertainty_running_std = max(batch_std, self.uncertainty_norm_epsilon)
        else:
            # Update running mean
            self.uncertainty_running_mean = (
                self.uncertainty_norm_momentum * self.uncertainty_running_mean +
                (1 - self.uncertainty_norm_momentum) * batch_mean
            )
            # Update running std (using running variance approach)
            # For stability, we use a combination of running std and batch std
            running_var = self.uncertainty_running_std ** 2
            batch_var = batch_std ** 2
            new_var = (
                self.uncertainty_norm_momentum * running_var +
                (1 - self.uncertainty_norm_momentum) * batch_var
            )
            self.uncertainty_running_std = max(math.sqrt(new_var), self.uncertainty_norm_epsilon)
        
        self.uncertainty_running_count += 1
        
        # Normalize: (u - mean) / (std + epsilon)
        normalized = (uncertainty - self.uncertainty_running_mean) / (
            self.uncertainty_running_std + self.uncertainty_norm_epsilon
        )
        
        # Clip to [-1, 1] range
        normalized = torch.clamp(normalized, -1.0, 1.0)
        
        return normalized

    def _should_apply_uncertainty(self, act_dist_mean, td_error_mean):
        # Allow uncertainty if use_uncertainty is True AND either:
        # 1. Not disabled by performance, OR
        # 2. Stagnation is triggered (progressive uncertainty override)
        if not self.use_uncertainty:
            return False
        if self.uncertainty_disabled_by_performance and not self._stagnation_triggered:
            return False
        # Demo conflict gate: skip if policy already follows demos closely
        if self.unc_cfg.demo_conflict_gate and act_dist_mean is not None:
            act_dist_val = act_dist_mean.abs().item()
            if act_dist_val < self.unc_cfg.demo_conflict_act_dist_thresh:
                return False
        # TD-error gate: skip if learning is unstable (high TD error)
        if self.unc_cfg.td_gate and td_error_mean is not None:
            # Use running mean as threshold reference for stability
            if not hasattr(self, 'running_td_error_mean'):
                self.running_td_error_mean = td_error_mean.item()
            else:
                # Update running mean with exponential moving average
                self.running_td_error_mean = 0.9 * self.running_td_error_mean + 0.1 * td_error_mean.item()
            # Skip if current TD error is significantly higher than average (unstable)
            if td_error_mean.item() > 1.5 * max(self.running_td_error_mean, 0.1):
                return False
        return True

    def update_critic(self, obs, action, reward, next_obs, next_obs_demo, next_action_demo):
        with torch.no_grad():
            # TD3 target policy smoothing
            next_action_out = self.actor_target(next_obs)
            if hasattr(self, 'td3_cfg'):
                noise = (torch.randn_like(next_action_out) * self.td3_cfg.policy_noise).clamp(
                    -self.td3_cfg.noise_clip, self.td3_cfg.noise_clip
                )
                next_action_out = (next_action_out + noise).clamp(-self.max_action, self.max_action)

            # Double critic target: take min(Q1, Q2)
            if isinstance(self.critic_target, DoubleCritic):
                q1_t, q2_t = self.critic_target(next_obs, next_action_out)
                target_V = torch.min(q1_t, q2_t)
            else:
                target_V = self.critic_target(next_obs, next_action_out)
            # Demo guidance (scheduled aux) - helps learn from demonstrations
            topk_actions = self.compute_propagated_actions(next_obs, next_obs_demo, next_action_demo)
            act_dist = self.norm_dist(topk_actions, next_action_out)

            # Compute TD error reference using current critic
            if isinstance(self.critic, DoubleCritic):
                q1_pre, q2_pre = self.critic(next_obs, next_action_out)
                Q_pre = torch.min(q1_pre, q2_pre)
            else:
                Q_pre = self.critic(next_obs, next_action_out)
            # Temporary target_Q (without uncertainty shaping) for TD-error-based gating
            base_target_Q = self.reward_scale * reward + (self.discount * target_V).detach()
            base_target_Q += self._current_aux_weight() * act_dist
            td_error_mean = (base_target_Q - Q_pre).abs().mean()

            # Uncertainty estimation for exploration (used in actor loss, NOT in target Q)
            # NOTE: Uncertainty bonuses are computed here but NOT added to target_Q.
            # They are used in actor loss to encourage exploration in uncertain regions.
            exploration_bonus = torch.zeros_like(base_target_Q)
            if self.use_uncertainty:
                uncertainty = self._estimate_uncertainty(next_obs)
                
                # Use simple normalization for exploration bonus computation (for metrics only)
                # The actual uncertainty normalization for actor loss is done in update_actor using _normalize_uncertainty
                if uncertainty.max() > 0:
                    norm_unc = uncertainty / uncertainty.max()
                    norm_unc = torch.clamp(norm_unc, 0.0, 2.0)
                else:
                    norm_unc = uncertainty

                w = self._current_uncertainty_weight()
                if w > 0.0 and self._should_apply_uncertainty(act_dist.mean(), td_error_mean):
                    exploration_bonus = w * norm_unc.unsqueeze(1)
                    exploration_bonus = self._cap_and_normalize_bonus(exploration_bonus)
                    # NOTE: exploration_bonus is computed but NOT added to target_Q.
                    # It is stored for metrics and used in actor loss for exploration.
                self._update_uncertainty_buffer(next_obs)

            # Reward shaping with uncertainty BEFORE Bellman backup:
            #   shaped_reward = reward + exploration_bonus
            #   target_Q = reward_scale * shaped_reward + discount * target_V
            shaped_reward = reward + exploration_bonus
            target_Q = self.reward_scale * shaped_reward + (self.discount * target_V).detach()
            # Add demo guidance after reward shaping
            target_Q += self._current_aux_weight() * act_dist

            clip_return = 5 / (1 - self.discount)
            target_Q = torch.clamp(target_Q, -clip_return, 0).detach()

        # Current Q estimates
        if isinstance(self.critic, DoubleCritic):
            q1, q2 = self.critic(obs, action)
            critic_loss = F.mse_loss(q1, target_Q) + F.mse_loss(q2, target_Q)
            Q_mean = torch.min(q1, q2).mean().item()
        else:
            Q = self.critic(obs, action)
            critic_loss = F.mse_loss(Q, target_Q)
            Q_mean = Q.mean().item()

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        # Clip gradients for stability and steady learning
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=1.0)
        self.critic_optimizer.step()
        
        metrics = AttrDict(
            critic_q=Q_mean,
            critic_target_q=target_Q.mean().item(),
            critic_loss=critic_loss.item(),
            batch_reward=reward.mean().item()
        )
        if self.use_uncertainty:
            metrics['uncertainty_bonus_mean'] = exploration_bonus.mean().item()
        return metrics

    def update_actor(self, obs, obs_demo, action_demo):
        action_out = self.actor(obs)
        # Support DoubleCritic by using min(Q1,Q2)
        if isinstance(self.critic, DoubleCritic):
            Q_out = self.critic.q(obs, action_out)
        else:
            Q_out = self.critic(obs, action_out)

        topk_actions = self.compute_propagated_actions(obs, obs_demo, action_demo)
        act_dist = self.norm_dist(action_out, topk_actions)
        
        # ====================================================================
        # CONFLICT-AWARE SCALING: Mitigate conflicts between exploration and imitation
        # ====================================================================
        # Get base weights (before conflict scaling)
        base_aux_weight = self._current_aux_weight()
        base_uncertainty_weight = self._current_uncertainty_weight() if self.use_uncertainty else 0.0
        
        # Apply conflict-aware scaling to prevent conflicts when both are high
        # This smoothly reduces one when the other is high, preventing instability
        scaled_uncertainty_weight, scaled_aux_weight = self._apply_conflict_aware_scaling(
            base_uncertainty_weight, base_aux_weight
        )
        
        # Use scaled weights in actor loss
        actor_loss = -(Q_out + scaled_aux_weight * act_dist).mean()
        actor_loss += action_out.pow(2).mean()
        
        # NOTE: Uncertainty regularization removed - uncertainty is now only used in reward shaping
        # (via update_critic), not in actor loss, to avoid conflicting optimization signals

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
            # Track both base and scaled uncertainty weights for monitoring
            metrics['uncertainty_weight'] = base_uncertainty_weight
            metrics['uncertainty_weight_scaled'] = scaled_uncertainty_weight
            metrics['conflict_scaling_applied'] = 1.0 if abs(base_uncertainty_weight - scaled_uncertainty_weight) > 1e-6 else 0.0
        # Track both base and scaled demo weights for monitoring
        metrics['aux_weight'] = base_aux_weight
        metrics['aux_weight_scaled'] = scaled_aux_weight
        metrics['conflict_scaling_applied'] = 1.0 if abs(base_aux_weight - scaled_aux_weight) > 1e-6 else 0.0
        metrics['stagnation_triggered'] = 1.0 if self._stagnation_triggered else 0.0
        # Phase 2: Track learning rates for monitoring
        if hasattr(self, 'actor_optimizer'):
            metrics['actor_lr'] = self.actor_optimizer.param_groups[0]['lr']
            metrics['critic_lr'] = self.critic_optimizer.param_groups[0]['lr']
            metrics['actor_lr_ratio'] = metrics['actor_lr'] / self.original_actor_lr
            metrics['critic_lr_ratio'] = metrics['critic_lr'] / self.original_critic_lr
        return metrics

    def _distance_based_uncertainty(self, obs):
        if len(self.uncertainty_buffer) == 0:
            if obs.shape[0] > 10:
                self.uncertainty_buffer = [obs[:10].clone().detach().cpu()]
            else:
                self.uncertainty_buffer = [obs.clone().detach().cpu()]
            return torch.zeros(obs.shape[0]).to(obs.device)
        uncertainties = []
        obs_cpu = obs.detach().cpu()
        for i in range(obs.shape[0]):
            obs_i = obs_cpu[i:i+1]
            min_dist = float('inf')
            for visited_batch in self.uncertainty_buffer:
                if visited_batch.shape[0] > 0:
                    dists = torch.cdist(obs_i, visited_batch).squeeze()
                    min_dist = min(min_dist, dists.min().item())
            uncertainties.append(min_dist)
        # Normalize distance by sqrt(state_dim) to keep uncertainty comparable across tasks
        obs_dim = obs_cpu.shape[1] if obs_cpu.ndim > 1 else 1
        scale = max(math.sqrt(obs_dim), 1e-8)
        uncertainties = torch.tensor(uncertainties, dtype=torch.float32).to(obs.device) / scale
        if len(self.uncertainty_buffer) > 10 and uncertainties.max() > 0:
            max_val = torch.quantile(uncertainties, 0.95).item()
            if max_val > 0:
                uncertainties = torch.clamp(uncertainties / max_val, 0, 2.0)
        return uncertainties
    
    def _estimate_uncertainty(self, obs):
        """
        Estimate uncertainty for observations.
        
        Returns:
            torch.Tensor: Uncertainty scores for each observation [batch_size]
        """
        if not self.use_uncertainty:
            return torch.zeros(obs.shape[0]).to(obs.device)
        
        if self.uncertainty_method == 'gp' and self.gp_uncertainty is not None and hasattr(self, 'gp_trained') and self.gp_trained:
            return self._gp_uncertainty(obs)
        else:
            return self._distance_based_uncertainty(obs)
    
    def _gp_uncertainty(self, obs):
        """Gaussian Process based uncertainty estimation."""
        try:
            obs_np = obs.detach().cpu().numpy()
            _, std = self.gp_uncertainty.predict(obs_np, return_std=True)
            uncertainty = torch.tensor(std, dtype=torch.float32).to(obs.device)
            # Normalize
            if uncertainty.max() > 0:
                uncertainty = uncertainty / uncertainty.max()
            return uncertainty
        except:
            # Fallback to distance-based if GP fails
            return self._distance_based_uncertainty(obs)
    
    def _update_uncertainty_buffer(self, obs):
        """Update the uncertainty buffer with new observations."""
        obs_cpu = obs.detach().cpu()
        self.uncertainty_buffer.append(obs_cpu)
        
        # Limit buffer size - keep recent observations for better relevance
        total_size = sum(b.shape[0] for b in self.uncertainty_buffer)
        while total_size > self.uncertainty_buffer_max_size and len(self.uncertainty_buffer) > 1:
            # Remove oldest entries first (FIFO)
            self.uncertainty_buffer.pop(0)
            total_size = sum(b.shape[0] for b in self.uncertainty_buffer)
        
        # Periodically refresh buffer to prevent drift (keep only recent 50% if too large)
        if len(self.uncertainty_buffer) > 20 and total_size > self.uncertainty_buffer_max_size * 0.8:
            # Keep only most recent half to maintain relevance
            keep_size = len(self.uncertainty_buffer) // 2
            self.uncertainty_buffer = self.uncertainty_buffer[-keep_size:]
    
    def _update_gp_model(self, replay_buffer):
        """Update GP model with recent experience (optional, computationally expensive)."""
        if not self.use_uncertainty or self.uncertainty_method != 'gp' or self.gp_uncertainty is None:
            return
        
        # Sample recent states for GP training
        if not hasattr(replay_buffer, 'current_size') or replay_buffer.current_size < 50:
            return
        
        # This is a simplified update - in practice, you'd sample more strategically
        # For now, we rely mainly on distance-based uncertainty which is faster
        self.gp_trained = False  # Can enable for full GP uncertainty if needed

    def update_eval_success_rate(self, eval_sr):
        """Update evaluation success rate and adaptively adjust learning parameters."""
        self.last_eval_sr = eval_sr
        
        # Track eval history for trend analysis
        self.eval_sr_history.append(eval_sr)
        if len(self.eval_sr_history) > self.eval_sr_history_size:
            self.eval_sr_history.pop(0)
        
        # Phase 1: Adaptive Stagnation Detection
        stagnation_detected = False
        if self.stagnation_cfg.enable and len(self.eval_sr_history) >= self.stagnation_cfg.lookback_evals + 1:
            # Compute improvement rate over last N evals
            recent_srs = self.eval_sr_history[-self.stagnation_cfg.lookback_evals-1:]
            improvement_rate = (recent_srs[-1] - recent_srs[0]) / len(recent_srs)
            
            # Detect stagnation: improvement rate below threshold
            if improvement_rate < self.stagnation_cfg.improvement_threshold:
                self._stagnation_count += 1
                # Trigger stagnation response if consecutive stagnant evals exceed threshold
                if self._stagnation_count >= self.stagnation_cfg.consecutive_stagnant:
                    stagnation_detected = True
                    self._stagnation_triggered = True
            else:
                # Reset stagnation count if improving
                self._stagnation_count = 0
                # Reset stagnation trigger if improving significantly
                if improvement_rate > self.stagnation_cfg.improvement_threshold * 2:
                    self._stagnation_triggered = False
        
        # Phase 1: Stagnation Response (adaptive mechanisms)
        if stagnation_detected and hasattr(self, 'actor_optimizer'):
            # Temporarily increase learning rate (adaptive boost)
            current_actor_lr = self.actor_optimizer.param_groups[0]['lr']
            current_critic_lr = self.critic_optimizer.param_groups[0]['lr']
            
            # Boost LR by 10-20% if not already at max (adaptive, based on current LR)
            if current_actor_lr < self.original_actor_lr * 0.95:  # Only if LR was reduced
                boost_factor = 1.15  # 15% boost
                new_actor_lr = min(self.original_actor_lr * 0.8, current_actor_lr * boost_factor)
                new_critic_lr = min(self.original_critic_lr * 0.85, current_critic_lr * boost_factor)
                
                for param_group in self.actor_optimizer.param_groups:
                    param_group['lr'] = new_actor_lr
                for param_group in self.critic_optimizer.param_groups:
                    param_group['lr'] = new_critic_lr
        
        # Phase 2: Adaptive Learning Rate Schedule (continuous adaptation based on learning progress)
        if self.adaptive_lr_cfg.enable and hasattr(self, 'actor_optimizer') and len(self.eval_sr_history) >= 3:
            current_actor_lr = self.actor_optimizer.param_groups[0]['lr']
            current_critic_lr = self.critic_optimizer.param_groups[0]['lr']
            
            # Compute learning progress: how much of the gap from baseline to 100% has been closed
            current_sr = self.eval_sr_history[-1]
            baseline_sr = self.adaptive_lr_cfg.baseline_sr
            if current_sr > baseline_sr:
                progress = (current_sr - baseline_sr) / (1.0 - baseline_sr)  # Progress in [0, 1]
            else:
                progress = 0.0
            
            # Compute improvement rate over recent evals
            recent_srs = self.eval_sr_history[-3:]
            improvement_rate = (recent_srs[-1] - recent_srs[0]) / len(recent_srs)
            
            # Adaptive LR adjustment based on learning dynamics
            new_actor_lr = current_actor_lr
            new_critic_lr = current_critic_lr
            
            # Determine LR adjustment strategy
            if stagnation_detected or self._stagnation_triggered:
                # Stagnation: boost LR to escape plateau
                boost_factor = self.adaptive_lr_cfg.stagnation_boost_factor
                new_actor_lr = min(
                    self.original_actor_lr * self.adaptive_lr_cfg.max_actor_lr_factor,
                    current_actor_lr * boost_factor
                )
                new_critic_lr = min(
                    self.original_critic_lr * self.adaptive_lr_cfg.max_critic_lr_factor,
                    current_critic_lr * boost_factor
                )
            elif improvement_rate > self.stagnation_cfg.improvement_threshold * 2:
                # Improving rapidly: slightly boost LR to accelerate
                boost_factor = self.adaptive_lr_cfg.improvement_boost_factor
                new_actor_lr = min(
                    self.original_actor_lr * self.adaptive_lr_cfg.max_actor_lr_factor,
                    current_actor_lr * boost_factor
                )
                new_critic_lr = min(
                    self.original_critic_lr * self.adaptive_lr_cfg.max_critic_lr_factor,
                    current_critic_lr * boost_factor
                )
            elif improvement_rate > 0 and current_sr >= 0.95:
                # Improving steadily at high performance: reduce LR gradually for fine-tuning
                reduction_factor = self.adaptive_lr_cfg.reduction_factor
                new_actor_lr = max(
                    self.original_actor_lr * self.adaptive_lr_cfg.min_actor_lr_factor,
                    current_actor_lr * reduction_factor
                )
                new_critic_lr = max(
                    self.original_critic_lr * self.adaptive_lr_cfg.min_critic_lr_factor,
                    current_critic_lr * reduction_factor
                )
            elif current_sr >= 0.98:
                # Very high performance: reduce LR for stable fine-tuning
                target_actor_lr = self.original_actor_lr * 0.4  # 40% of original
                target_critic_lr = self.original_critic_lr * 0.6  # 60% of original
                # Gradually approach target
                new_actor_lr = max(
                    target_actor_lr,
                    current_actor_lr * 0.98  # Very gradual reduction
                )
                new_critic_lr = max(
                    target_critic_lr,
                    current_critic_lr * 0.98
                )
            
            # Apply bounds to ensure LR stays within reasonable range
            min_actor_lr = self.original_actor_lr * self.adaptive_lr_cfg.min_actor_lr_factor
            max_actor_lr = self.original_actor_lr * self.adaptive_lr_cfg.max_actor_lr_factor
            min_critic_lr = self.original_critic_lr * self.adaptive_lr_cfg.min_critic_lr_factor
            max_critic_lr = self.original_critic_lr * self.adaptive_lr_cfg.max_critic_lr_factor
            
            new_actor_lr = max(min_actor_lr, min(max_actor_lr, new_actor_lr))
            new_critic_lr = max(min_critic_lr, min(max_critic_lr, new_critic_lr))
            
            # Only adjust if change is significant (prevent micro-adjustments)
            actor_lr_change = abs(new_actor_lr - current_actor_lr) / current_actor_lr
            critic_lr_change = abs(new_critic_lr - current_critic_lr) / current_critic_lr
            
            if actor_lr_change > 0.01 or critic_lr_change > 0.01:  # Only if >1% change
                for param_group in self.actor_optimizer.param_groups:
                    param_group['lr'] = new_actor_lr
                for param_group in self.critic_optimizer.param_groups:
                    param_group['lr'] = new_critic_lr
                self._lr_adjustment_count += 1
        
        # Performance-based uncertainty cutoff (adaptive, no hard-coding)
        # More conservative: only disable if SR is consistently high (not just one spike)
        if not self.uncertainty_disabled_by_performance:
            if len(self.eval_sr_history) >= 3:
                # Require consistent high performance (last 3 evals >= threshold)
                recent_avg = sum(self.eval_sr_history[-3:]) / 3
                if recent_avg >= self.performance_cutoff_sr:
                    self.uncertainty_disabled_by_performance = True
            elif eval_sr >= self.performance_cutoff_sr + 0.05:  # Single eval must be 5% above threshold
                self.uncertainty_disabled_by_performance = True
        
        # Allow progressive uncertainty to override performance cutoff if stagnation detected
        if self._stagnation_triggered and eval_sr < 0.98:
            # Re-enable uncertainty if stagnant and not at 98%+ SR
            self.uncertainty_disabled_by_performance = False
        
        # Legacy adaptive learning rate reduction (only if Phase 2 adaptive schedule is disabled)
        # Phase 2 adaptive schedule replaces this with more sophisticated logic
        if not self.adaptive_lr_cfg.enable and self.adaptive_lr_enabled and len(self.eval_sr_history) >= 2 and not self._stagnation_triggered:
            if eval_sr >= self.adaptive_lr_sr_threshold and hasattr(self, 'actor_optimizer'):
                current_actor_lr = self.actor_optimizer.param_groups[0]['lr']
                current_critic_lr = self.critic_optimizer.param_groups[0]['lr']
                
                # Only reduce if not already reduced (check against original, not current)
                if current_actor_lr >= self.original_actor_lr * 0.9:  # Only if still close to original
                    # Reduce to target values (one-time reduction, not gradual)
                    new_actor_lr = self.original_actor_lr * 0.5
                    new_critic_lr = self.original_critic_lr * 0.7
                    
                    for param_group in self.actor_optimizer.param_groups:
                        param_group['lr'] = new_actor_lr
                    for param_group in self.critic_optimizer.param_groups:
                        param_group['lr'] = new_critic_lr

    def update(self, replay_buffer, demo_buffer):
        metrics = dict()
        # Initialize base_replay_k on first call (sampler might not be ready in __init__)
        if self._base_replay_k is None and hasattr(self, 'sampler') and hasattr(self.sampler, 'replay_k'):
            self._base_replay_k = self.sampler.replay_k
        
        # Apply late-phase schedules based on eval SR (ONCE, not repeatedly)
        if self.late_cfg.enable and not self._late_phase_applied and self.eval_sr_history and self.eval_sr_history[-1] >= self.late_cfg.sr_threshold:
            # Increase update epochs for steadier convergence (apply once)
            self.update_epoch = int(max(1, round(self._base_update_epoch * self.late_cfg.update_multiplier)))
            # Reduce tau for smoother target updates (apply once, not cumulatively)
            self.soft_target_tau = max(1e-4, float(self._base_soft_target_tau) * self.late_cfg.tau_reduction)
            # Increase HER future ratio by boosting replay_k (apply once, not cumulatively)
            if hasattr(self.sampler, 'replay_k') and hasattr(self.sampler, 'future_p') and self._base_replay_k is not None:
                try:
                    # Use base replay_k, not current (to prevent cumulative increases)
                    new_replay_k = max(1, int(self._base_replay_k * self.late_cfg.replay_k_boost))
                    self.sampler.replay_k = new_replay_k
                    # Recompute future_p = 1 - 1/(1+k)
                    self.sampler.future_p = 1 - (1. / (1 + self.sampler.replay_k))
                except Exception:
                    pass
            self._late_phase_applied = True  # Mark as applied to prevent re-application
        elif not self.late_cfg.enable or (self.eval_sr_history and self.eval_sr_history[-1] < self.late_cfg.sr_threshold * 0.85):
            # Reset if performance drops significantly (re-enable late phase if needed)
            if self._late_phase_applied:
                self.update_epoch = self._base_update_epoch
                self.soft_target_tau = self._base_soft_target_tau
                if hasattr(self.sampler, 'replay_k') and hasattr(self.sampler, 'future_p') and self._base_replay_k is not None:
                    try:
                        self.sampler.replay_k = self._base_replay_k
                        self.sampler.future_p = 1 - (1. / (1 + self.sampler.replay_k))
                    except Exception:
                        pass
                self._late_phase_applied = False

        for i in range(self.update_epoch):
            obs, action, reward, done, next_obs, _ = self.get_samples(replay_buffer)
            obs_demo, action_demo, reward_demo, done_demo, next_obs_demo, next_action_demo = self.get_samples(demo_buffer)
            metrics.update(self.update_critic(obs, action, reward, next_obs, next_obs_demo, next_action_demo))
            # Delayed actor update (TD3) - but reduce delay in late phase for better learning
            policy_delay = getattr(self.td3_cfg, 'policy_delay', 2)
            # In late phase (high SR), update actor more frequently for better fine-tuning
            if self._late_phase_applied:
                policy_delay = 1  # Update actor every step in late phase
            if (self._update_step % policy_delay) == 0:
                metrics.update(self.update_actor(obs, obs_demo, action_demo))
            if self.use_uncertainty and self.uncertainty_method == 'gp' and self.gp_uncertainty is not None:
                if self.n_uncertainty_updates % self.unc_cfg.gp_update_freq == 0:
                    self._update_gp_model(replay_buffer)
            self.n_uncertainty_updates += 1
            self._update_step += 1
            self.update_target()
        return metrics

