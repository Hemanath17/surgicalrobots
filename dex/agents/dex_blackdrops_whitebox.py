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

# Import task detection utility (with fallback if not available)
try:
    from metaworld_integration.utils.task_detector import is_metaworld_task, is_surrol_task
except (ImportError, ValueError):
    # Fallback: define simple task detection if metaworld_integration not available
    def is_metaworld_task(task_name: str) -> bool:
        if not task_name:
            return False
        task_lower = str(task_name).lower()
        return 'metaworld' in task_lower or 'mt' in task_lower
    
    def is_surrol_task(task_name: str) -> bool:
        if not task_name:
            return False
        task_lower = str(task_name).lower()
        surrol_patterns = ['needle', 'peg', 'gauze', 'tissue', 'regrasp', 'surrol']
        return any(pattern in task_lower for pattern in surrol_patterns)


class DEXBlackDROPSWhiteBox(DEXBlackDROPS):
    """
    Enhanced DEX-BlackDROPS with Half White Box physics integration.
    
    Combines:
    - DEX: Demonstration-guided exploration
    - BlackDROPS: Uncertainty-based exploration
    - WhiteBox: Physics constraints and guidance
    """
    
    def __init__(self, env_params, sampler, agent_cfg):
        # Get task name first to apply task-specific overrides before calling super()
        task_name = ''
        if hasattr(agent_cfg, 'task_name') and agent_cfg.task_name:
            task_name = str(agent_cfg.task_name).lower()
        elif 'task_name' in agent_cfg and agent_cfg['task_name']:
            task_name = str(agent_cfg['task_name']).lower()
        
        # Check for task-specific hyperparameter overrides and apply them
        task_specific_cfg = agent_cfg.get('task_specific_hyperparameters', AttrDict())
        task_key = None
        if 'gauze' in task_name or 'tissue' in task_name:
            task_key = 'gauze_retrieve'
        elif 'needle' in task_name and 'pick' in task_name:
            task_key = 'needle_pick'
        elif 'peg' in task_name and 'transfer' in task_name:
            task_key = 'peg_transfer'
        
        # Apply task-specific overrides if available
        if task_key and task_key in task_specific_cfg:
            task_overrides = task_specific_cfg[task_key]
            # Override agent_cfg values with task-specific values
            for key, value in task_overrides.items():
                agent_cfg[key] = value
            print(f"[Task-Specific] Applied {task_key} hyperparameter overrides: {list(task_overrides.keys())}")
        
        super().__init__(env_params, sampler, agent_cfg)
        
        # Store agent_cfg for learning rate adjustment
        self._agent_cfg = agent_cfg
        
        # Store task name for later use (ensure it's set)
        if not hasattr(self, 'task_name') or not self.task_name:
            self.task_name = task_name
        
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
            task_physics_cfg = AttrDict()
            if hasattr(self.whitebox_cfg, 'task_physics'):
                task_physics_cfg = self.whitebox_cfg.task_physics
            elif 'task_physics' in self.whitebox_cfg:
                task_physics_cfg = AttrDict(self.whitebox_cfg['task_physics'])
        
        # Check for task-specific hyperparameter overrides
        task_specific_cfg = agent_cfg.get('task_specific_hyperparameters', AttrDict())
        task_key = None
        if 'gauze' in task_name or 'tissue' in task_name:
            task_key = 'gauze_retrieve'
        elif 'needle' in task_name and 'pick' in task_name:
            task_key = 'needle_pick'
        elif 'peg' in task_name and 'transfer' in task_name:
            task_key = 'peg_transfer'
        
        # Apply task-specific overrides if available
        if task_key and task_key in task_specific_cfg:
            task_overrides = task_specific_cfg[task_key]
            # Override agent_cfg values with task-specific values
            for key, value in task_overrides.items():
                agent_cfg[key] = value
            print(f"[Task-Specific] Applied {task_key} hyperparameter overrides")
            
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
            # Check for task-specific WhiteBox phase overrides
            task_whitebox_phase1 = agent_cfg.get('whitebox_phase1_end_episode', None)
            task_whitebox_phase2 = agent_cfg.get('whitebox_phase2_end_episode', None)
            task_whitebox_phase3 = agent_cfg.get('whitebox_phase3_end_episode', None)
            
            # Use task-specific WhiteBox phases if provided, otherwise use phased_training config
            if task_whitebox_phase1 is not None:
                self.phase1_end_episode = task_whitebox_phase1
            else:
                self.phase1_end_episode = self.phased_training.get('phase1_end_episode', 750)
            
            if task_whitebox_phase2 is not None:
                self.phase2_end_episode = task_whitebox_phase2
            else:
                self.phase2_end_episode = self.phased_training.get('phase2_end_episode', 1100)
            
            if task_whitebox_phase3 is not None:
                self.phase3_end_episode = task_whitebox_phase3
            else:
                self.phase3_end_episode = self.phased_training.get('phase3_end_episode', 1500)
            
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
        
        # Adaptive blend factor configuration
        self.adaptive_blend_cfg = self.whitebox_cfg.get('adaptive_blend_factor_config', AttrDict())
        self.adaptive_blend_enabled = self.adaptive_blend_cfg.get('enabled', False)
        self.last_eval_sr = 0.0  # Track last evaluation SR for adaptive blend factor
        self._maintenance_100pct_activated = False  # Track if 100% SR maintenance mode is active
        self._maintenance_whitebox_disabled = False  # Track if WhiteBox is disabled in maintenance mode
        self._original_update_epoch = self.update_epoch  # Store original update_epoch for maintenance mode
        
        # Early learning boost configuration (may be overridden by task-specific config)
        self.early_phase1_cfg = AttrDict(
            actor_lr=agent_cfg.get('early_phase1_actor_lr', None),
            critic_lr=agent_cfg.get('early_phase1_critic_lr', None),
            aux_weight=agent_cfg.get('early_phase1_aux_weight', None),
            end_episode=agent_cfg.get('early_phase1_end_episode', 600)
        )
        
        # Update aux_cfg if task-specific aux_weight or aux_min_weight was set (after parent init)
        if hasattr(self, 'aux_cfg'):
            if 'aux_weight' in agent_cfg:
                self.aux_cfg.max_weight = agent_cfg.get('aux_max_weight', agent_cfg.get('aux_weight', self.aux_cfg.max_weight))
            if 'aux_min_weight' in agent_cfg:
                self.aux_cfg.min_weight = agent_cfg.get('aux_min_weight', self.aux_cfg.min_weight)
        self.early_phase1_enabled = (
            self.early_phase1_cfg.actor_lr is not None or
            self.early_phase1_cfg.critic_lr is not None or
            self.early_phase1_cfg.aux_weight is not None
        )
        
        # Adaptive WhiteBox activation configuration (legacy, kept for backward compatibility)
        self.adaptive_whitebox_cfg = AttrDict(
            enabled=True,  # Always enabled for adaptive activation
            struggle_sr_threshold=0.70,  # Activate if SR < 70% (agent struggling)
            performance_drop_threshold=0.05,  # Activate if SR drops by 5%
            min_activation_interval=50,  # Activate at least once every 50 episodes
            last_activation_episode=-1  # Track last activation
        )
        if hasattr(self.whitebox_cfg, 'adaptive_whitebox'):
            self.adaptive_whitebox_cfg.update(self.whitebox_cfg.adaptive_whitebox)
        
        # New adaptive activation configuration (config-driven, no hardcoding)
        phased_training_cfg = self.whitebox_cfg.get('phased_training', AttrDict())
        self.adaptive_activation_cfg = AttrDict(
            enabled=phased_training_cfg.get('adaptive_activation', AttrDict()).get('enabled', True),
            rolling_sr_window_size=phased_training_cfg.get('adaptive_activation', AttrDict()).get('rolling_sr_window_size', 5),
            rolling_sr_threshold=phased_training_cfg.get('adaptive_activation', AttrDict()).get('rolling_sr_threshold', 0.70),
            uncertainty_mean_window_size=phased_training_cfg.get('adaptive_activation', AttrDict()).get('uncertainty_mean_window_size', 100),
            uncertainty_collapse_threshold=phased_training_cfg.get('adaptive_activation', AttrDict()).get('uncertainty_collapse_threshold', 0.10),
            sr_target=phased_training_cfg.get('adaptive_activation', AttrDict()).get('sr_target', 0.85),
            min_evaluations_for_activation=phased_training_cfg.get('adaptive_activation', AttrDict()).get('min_evaluations_for_activation', 3)
        )
        
        # Initialize uncertainty tracking
        self.uncertainty_history = []  # Track uncertainty values for mean computation
        self.uncertainty_mean = None  # Current mean uncertainty
        
        # Adaptive warm-up tracking
        self._warmup_active = False  # Whether warm-up is currently active
        self._warmup_complete = False  # Whether warm-up has completed
        self._obs_norm_history = []  # Track observation normalizer mean/std for stability check
        self._td_error_history = []  # Track TD errors for variance check
        self._warmup_cfg = AttrDict(
            enabled=True,  # Enable adaptive warm-up
            min_episodes=10,  # Minimum warm-up episodes (safety)
            max_episodes=200,  # Maximum warm-up episodes (safety cap)
            obs_norm_stability_window=10,  # Episodes to check for observation norm stability
            obs_norm_variance_threshold=0.01,  # Variance threshold for observation norm stability
            td_error_variance_window=20,  # Episodes to check for TD error variance
            td_error_variance_threshold=0.05,  # Variance threshold for TD error stability
            disable_whitebox_during_warmup=True,  # Disable WhiteBox during warm-up
            disable_uncertainty_during_warmup=True,  # Disable uncertainty during warm-up
        )
        # Load warm-up config from metaworld_finetuning if available
        if hasattr(agent_cfg, 'task_specific_hyperparameters'):
            task_specific = agent_cfg.get('task_specific_hyperparameters', {})
            task_name = getattr(self, 'task_name', '').lower().replace('-', '_').replace(' ', '_')
            for task_key, task_cfg in task_specific.items():
                if task_key in task_name or task_name in task_key:
                    mw_cfg = task_cfg.get('metaworld_finetuning', {})
                    if mw_cfg and isinstance(mw_cfg, dict) and 'adaptive_warmup' in mw_cfg:
                        self._warmup_cfg.update(mw_cfg['adaptive_warmup'])
                    break
        
        # Adaptive warm-up tracking
        self._warmup_active = False  # Whether warm-up is currently active
        self._warmup_complete = False  # Whether warm-up has completed
        self._obs_norm_history = []  # Track observation normalizer mean/std for stability check
        self._td_error_history = []  # Track TD errors for variance check
        self._warmup_cfg = AttrDict(
            enabled=True,  # Enable adaptive warm-up
            min_episodes=10,  # Minimum warm-up episodes (safety)
            max_episodes=200,  # Maximum warm-up episodes (safety cap)
            obs_norm_stability_window=10,  # Episodes to check for observation norm stability
            obs_norm_variance_threshold=0.01,  # Variance threshold for observation norm stability
            td_error_variance_window=20,  # Episodes to check for TD error variance
            td_error_variance_threshold=0.05,  # Variance threshold for TD error stability
            disable_whitebox_during_warmup=True,  # Disable WhiteBox during warm-up
            disable_uncertainty_during_warmup=True,  # Disable uncertainty during warm-up
        )
        # Load warm-up config from metaworld_finetuning if available
        if hasattr(self.whitebox_cfg, 'metaworld_finetuning'):
            mw_cfg = self.whitebox_cfg.metaworld_finetuning
            if hasattr(mw_cfg, 'adaptive_warmup'):
                self._warmup_cfg.update(mw_cfg.adaptive_warmup)
        # Also check task-specific config
        if hasattr(agent_cfg, 'task_specific_hyperparameters'):
            task_specific = agent_cfg.get('task_specific_hyperparameters', {})
            task_name = getattr(self, 'task_name', '').lower().replace('-', '_').replace(' ', '_')
            for task_key, task_cfg in task_specific.items():
                if task_key in task_name or task_name in task_key:
                    mw_cfg = task_cfg.get('metaworld_finetuning', {})
                    if mw_cfg and hasattr(mw_cfg, 'adaptive_warmup'):
                        self._warmup_cfg.update(mw_cfg.adaptive_warmup)
                    break
        
        # Performance-based gating configuration
        self.performance_gating_cfg = AttrDict(
            enabled=True,  # Enable performance-based gating
            rolling_window_size=5,  # Use last N evaluations for rolling average (3-5 recommended)
            tolerance=0.05,  # Tolerance below baseline (5% default)
            min_blend_factor=0.0,  # Minimum blend factor when below baseline
            max_blend_factor=1.0,  # Maximum blend factor multiplier (1.0 = no cap increase)
            blend_reduction_rate=0.1,  # Rate at which blend reduces when below baseline (per eval)
            blend_increase_rate=0.05,  # Rate at which blend increases when above baseline (per eval)
            dex_baseline_sr=None  # DEX baseline SR for current task (loaded from config or computed)
        )
        if hasattr(self.whitebox_cfg, 'performance_gating'):
            self.performance_gating_cfg.update(self.whitebox_cfg.performance_gating)
        
        # Try to load DEX baseline SR from config if available
        if hasattr(agent_cfg, 'dex_baseline_sr') and agent_cfg.dex_baseline_sr is not None:
            self.performance_gating_cfg.dex_baseline_sr = float(agent_cfg.dex_baseline_sr)
        elif 'dex_baseline_sr' in agent_cfg and agent_cfg['dex_baseline_sr'] is not None:
            self.performance_gating_cfg.dex_baseline_sr = float(agent_cfg['dex_baseline_sr'])
        
        # Track current blend factor adjustment (for gradual changes)
        self.current_blend_adjustment = 1.0  # Start at 100% of configured blend factor
        
        # Drop detection and recovery configuration (Priority 3)
        self.drop_detection_enabled = True
        self.drop_threshold = 0.10  # Detect drops > 10%
        self.uncertainty_re_enable_on_drop = True  # Re-enable uncertainty if drop detected
        self.last_sr_before_drop = None  # Track SR before drop
        
        # Multi-phase performance-based configuration (for NeedlePick and GauzeRetrieve)
        task_specific = agent_cfg.get('task_specific_hyperparameters', {})
        needle_pick_cfg = task_specific.get('needle_pick', {})
        gauze_retrieve_cfg = task_specific.get('gauze_retrieve', {})
        
        # Check which task is using multi-phase performance
        use_multi_phase_needle = needle_pick_cfg.get('use_multi_phase_performance', False)
        use_multi_phase_gauze = gauze_retrieve_cfg.get('use_multi_phase_performance', False)
        
        # Determine which config to use based on task name
        if self.task_name == 'needle_pick' and use_multi_phase_needle:
            task_phase_cfg = needle_pick_cfg
            self.use_multi_phase_performance = True
        elif (self.task_name == 'gauze_retrieve' or 'gauze' in self.task_name.lower() or 'tissue' in self.task_name.lower()) and use_multi_phase_gauze:
            task_phase_cfg = gauze_retrieve_cfg
            self.use_multi_phase_performance = True
        else:
            task_phase_cfg = {}
            self.use_multi_phase_performance = False
        
        if self.use_multi_phase_performance:
            # Phase 1 (0-500): Target 70% SR
            self.phase1_cfg = AttrDict(
                end_episode=task_phase_cfg.get('phase1_end_episode', 500),
                target_sr=task_phase_cfg.get('phase1_target_sr', 0.70),
                uncertainty_max_weight=task_phase_cfg.get('phase1_uncertainty_max_weight', 0.18),
                actor_lr=task_phase_cfg.get('phase1_actor_lr', 1.5e-3),
                critic_lr=task_phase_cfg.get('phase1_critic_lr', 1.5e-3),
                aux_weight=task_phase_cfg.get('phase1_aux_weight', 10),
                aux_min_weight=task_phase_cfg.get('phase1_aux_min_weight', 9),
                whitebox_enabled=task_phase_cfg.get('phase1_whitebox_enabled', False)
            )
            
            # Phase 2 (500-1000): Target 80% SR
            self.phase2_cfg = AttrDict(
                end_episode=task_phase_cfg.get('phase2_end_episode', 1000),
                target_sr=task_phase_cfg.get('phase2_target_sr', 0.80),
                uncertainty_max_weight=task_phase_cfg.get('phase2_uncertainty_max_weight', 0.12),
                actor_lr=task_phase_cfg.get('phase2_actor_lr', 1.2e-3),
                critic_lr=task_phase_cfg.get('phase2_critic_lr', 1.2e-3),
                aux_weight=task_phase_cfg.get('phase2_aux_weight', 9),
                aux_min_weight=task_phase_cfg.get('phase2_aux_min_weight', 8),
                whitebox_enabled=task_phase_cfg.get('phase2_whitebox_enabled', False)
            )
            
            # Phase 3 (1000-1800): Target 90% SR
            self.phase3_cfg = AttrDict(
                end_episode=task_phase_cfg.get('phase3_end_episode', 1800),
                target_sr=task_phase_cfg.get('phase3_target_sr', 0.90),
                uncertainty_max_weight=task_phase_cfg.get('phase3_uncertainty_max_weight', 0.05),
                uncertainty_min_weight=task_phase_cfg.get('phase3_uncertainty_min_weight', 0.03),
                actor_lr=task_phase_cfg.get('phase3_actor_lr', 1.0e-3),
                critic_lr=task_phase_cfg.get('phase3_critic_lr', 1.0e-3),
                aux_weight=task_phase_cfg.get('phase3_aux_weight', 8),
                aux_min_weight=task_phase_cfg.get('phase3_aux_min_weight', 7),
                whitebox_enabled=task_phase_cfg.get('phase3_whitebox_enabled', True),
                whitebox_blend_start=task_phase_cfg.get('phase3_whitebox_blend_start', 0.01),
                whitebox_blend_end=task_phase_cfg.get('phase3_whitebox_blend_end', 0.02)
            )
            
            # Phase 4 (1800-2000): Target 100% SR
            self.phase4_cfg = AttrDict(
                end_episode=task_phase_cfg.get('phase4_end_episode', 2000),
                target_sr=task_phase_cfg.get('phase4_target_sr', 1.00),
                uncertainty_max_weight=task_phase_cfg.get('phase4_uncertainty_max_weight', 0.02),
                uncertainty_min_weight=task_phase_cfg.get('phase4_uncertainty_min_weight', 0.01),
                actor_lr=task_phase_cfg.get('phase4_actor_lr', 0.8e-3),
                critic_lr=task_phase_cfg.get('phase4_critic_lr', 0.8e-3),
                aux_weight=task_phase_cfg.get('phase4_aux_weight', 7),
                aux_min_weight=task_phase_cfg.get('phase4_aux_min_weight', 6),
                whitebox_enabled=task_phase_cfg.get('phase4_whitebox_enabled', True),
                whitebox_blend_start=task_phase_cfg.get('phase4_whitebox_blend_start', 0.02),
                whitebox_blend_end=task_phase_cfg.get('phase4_whitebox_blend_end', 0.03),
                maintenance_mode=task_phase_cfg.get('phase4_maintenance_mode', True),
                noise_eps=task_phase_cfg.get('phase4_noise_eps', 0.01),
                tau=task_phase_cfg.get('phase4_tau', 0.001)
            )
            
            # Performance-based gating
            self.performance_gating_enabled = task_phase_cfg.get('performance_gating_enabled', True)
            self.phase_transition_sr_tolerance = task_phase_cfg.get('phase_transition_sr_tolerance', 0.02)
            self.extend_phase_if_below_target = task_phase_cfg.get('extend_phase_if_below_target', True)
            self.max_phase_extension = task_phase_cfg.get('max_phase_extension', 200)
            self.phase_extensions = {1: 0, 2: 0, 3: 0, 4: 0}  # Track extensions per phase
            self.current_phase = 1  # Start in Phase 1
            self.current_episode = 0  # Initialize episode counter
            
            # CRITICAL FIX 1: Override unc_cfg.max_weight for Phase 1 immediately
            if hasattr(self, 'unc_cfg') and hasattr(self.phase1_cfg, 'uncertainty_max_weight'):
                self.unc_cfg.max_weight = self.phase1_cfg.uncertainty_max_weight
                print(f"[Multi-Phase] Phase 1: Set uncertainty_max_weight to {self.phase1_cfg.uncertainty_max_weight:.0%}")
            
            # CRITICAL FIX 2: Disable uncertainty annealing during Phase 1
            # Store original anneal_end_updates and extend it to after Phase 1
            if hasattr(self, 'unc_cfg'):
                self._original_anneal_end_updates = self.unc_cfg.anneal_end_updates
                # Extend anneal_end_updates to after Phase 1 (episode 500 = ~25000 updates)
                # Use 30000 updates to ensure uncertainty stays active through Phase 1
                self.unc_cfg.anneal_end_updates = 30000
                print(f"[Multi-Phase] Phase 1: Extended uncertainty annealing to {self.unc_cfg.anneal_end_updates} updates")
            
            # CRITICAL FIX 3: Apply Phase 1 learning rates immediately
            self._adjust_learning_rates()
            
            # CRITICAL FIX 4: Disable early_phase1 conflict
            self.early_phase1_enabled = False
            print(f"[Multi-Phase] Disabled early_phase1 to avoid conflict with multi-phase config")
            
            # CRITICAL FIX 5: Override aux_cfg for Phase 1
            if hasattr(self, 'aux_cfg'):
                self.aux_cfg.max_weight = self.phase1_cfg.aux_weight
                self.aux_cfg.min_weight = self.phase1_cfg.aux_min_weight
                print(f"[Multi-Phase] Phase 1: Set aux_weight to {self.phase1_cfg.aux_weight}, aux_min_weight to {self.phase1_cfg.aux_min_weight}")
            
            print(f"[Multi-Phase Performance] Enabled for {self.task_name}")
            print(f"  Phase 1 (0-{self.phase1_cfg.end_episode}): Target {self.phase1_cfg.target_sr:.0%} SR")
            print(f"  Phase 2 ({self.phase1_cfg.end_episode}-{self.phase2_cfg.end_episode}): Target {self.phase2_cfg.target_sr:.0%} SR")
            print(f"  Phase 3 ({self.phase2_cfg.end_episode}-{self.phase3_cfg.end_episode}): Target {self.phase3_cfg.target_sr:.0%} SR")
            print(f"  Phase 4 ({self.phase3_cfg.end_episode}-{self.phase4_cfg.end_episode}): Target {self.phase4_cfg.target_sr:.0%} SR")
        else:
            self.use_multi_phase_performance = False
    
    def set_current_episode(self, episode):
        """Update current episode number for phased training."""
        self.current_episode = episode
        # Update current phase if using multi-phase performance
        if self.use_multi_phase_performance:
            self._update_current_phase()
        # Adjust learning rates for early phase boost
        if self.early_phase1_enabled or self.use_multi_phase_performance:
            self._adjust_learning_rates()
    
    def _update_current_phase(self):
        """Update current phase based on episode and performance-based gating."""
        if not self.use_multi_phase_performance:
            return
        
        # Determine phase based on episode (with extensions)
        phase1_end = self.phase1_cfg.end_episode + self.phase_extensions.get(1, 0)
        phase2_end = self.phase2_cfg.end_episode + self.phase_extensions.get(2, 0)
        phase3_end = self.phase3_cfg.end_episode + self.phase_extensions.get(3, 0)
        
        # Determine new phase
        if self.current_episode <= phase1_end:
            new_phase = 1
        elif self.current_episode <= phase2_end:
            new_phase = 2
        elif self.current_episode <= phase3_end:
            new_phase = 3
        else:
            new_phase = 4
        
        # Performance-based gating: Don't advance phase if target not met
        # CRITICAL FIX 6: Use lower threshold for Phase 1 (30% instead of 50% - 2%)
        if self.performance_gating_enabled and hasattr(self, 'last_eval_sr'):
            if new_phase > self.current_phase:
                # Check if we should advance to next phase
                target_sr = getattr(self, f'phase{self.current_phase}_cfg').target_sr
                
                # Phase 1: Use lower threshold (30% instead of 50% - 2% = 48%)
                if self.current_phase == 1:
                    min_sr = 0.30  # 30% threshold for Phase 1 (more lenient)
                else:
                    min_sr = target_sr - self.phase_transition_sr_tolerance
                
                if self.last_eval_sr < min_sr:
                    # Target not met, extend current phase
                    if self.extend_phase_if_below_target:
                        if self.phase_extensions[self.current_phase] < self.max_phase_extension:
                            self.phase_extensions[self.current_phase] += 50  # Extend by 50 episodes
                            new_phase = self.current_phase  # Stay in current phase
                            if self.current_episode % 50 == 0:
                                print(f"[Multi-Phase] Phase {self.current_phase} extended: SR {self.last_eval_sr:.1%} < threshold {min_sr:.1%} (target {target_sr:.1%})")
        
        if new_phase != self.current_phase:
            print(f"[Multi-Phase] Transitioned to Phase {new_phase} at episode {self.current_episode}")
            # CRITICAL FIX: Update unc_cfg.max_weight when transitioning to new phase
            phase_cfg = getattr(self, f'phase{new_phase}_cfg', None)
            if phase_cfg and hasattr(phase_cfg, 'uncertainty_max_weight') and hasattr(self, 'unc_cfg'):
                self.unc_cfg.max_weight = phase_cfg.uncertainty_max_weight
                print(f"[Multi-Phase] Phase {new_phase}: Updated uncertainty_max_weight to {phase_cfg.uncertainty_max_weight:.0%}")
            
            # Update aux_cfg when transitioning
            if phase_cfg and hasattr(phase_cfg, 'aux_weight') and hasattr(self, 'aux_cfg'):
                self.aux_cfg.max_weight = phase_cfg.aux_weight
                self.aux_cfg.min_weight = getattr(phase_cfg, 'aux_min_weight', phase_cfg.aux_weight)
                print(f"[Multi-Phase] Phase {new_phase}: Updated aux_weight to {phase_cfg.aux_weight}, aux_min_weight to {self.aux_cfg.min_weight}")
        self.current_phase = new_phase
    
    def _get_current_phase_cfg(self):
        """Get configuration for current phase."""
        if not self.use_multi_phase_performance:
            return None
        return getattr(self, f'phase{self.current_phase}_cfg', None)
    
    def _current_aux_weight(self):
        """Override to add early learning boost for first 600 episodes or use phase-specific values."""
        # Multi-phase performance: Use phase-specific aux_weight
        # CRITICAL FIX: Disable early_phase1 when multi-phase is enabled
        if self.use_multi_phase_performance:
            phase_cfg = self._get_current_phase_cfg()
            if phase_cfg and hasattr(phase_cfg, 'aux_weight'):
                # Interpolate between aux_weight and aux_min_weight based on episode progress in phase
                if self.current_phase == 1:
                    phase_start = 0
                else:
                    prev_phase_cfg = getattr(self, f'phase{self.current_phase-1}_cfg', None)
                    phase_start = prev_phase_cfg.end_episode + self.phase_extensions.get(self.current_phase-1, 0) if prev_phase_cfg else 0
                phase_end = phase_cfg.end_episode + self.phase_extensions.get(self.current_phase, 0)
                if phase_end > phase_start:
                    progress = (self.current_episode - phase_start) / (phase_end - phase_start)
                    progress = max(0.0, min(1.0, progress))
                    aux_weight = phase_cfg.aux_weight * (1 - progress) + phase_cfg.aux_min_weight * progress
                    return aux_weight
                return phase_cfg.aux_weight
        
        # Get base aux weight from parent
        base_weight = super()._current_aux_weight()
        
        # Apply early learning boost if enabled and in early phase
        if (self.early_phase1_enabled and 
            self.early_phase1_cfg.aux_weight is not None and
            self.current_episode <= self.early_phase1_cfg.end_episode):
            # Use boosted aux_weight for early phase
            return self.early_phase1_cfg.aux_weight
        
        return base_weight
    
    def _current_uncertainty_weight(self):
        """Override to handle late-phase uncertainty for GauzeRetrieve stability, 100% SR maintenance, or multi-phase performance."""
        # Multi-phase performance: Use phase-specific uncertainty
        if self.use_multi_phase_performance:
            phase_cfg = self._get_current_phase_cfg()
            if phase_cfg:
                # Get base uncertainty weight from parent
                base_weight = super()._current_uncertainty_weight()
                
                # Override with phase-specific max weight
                if hasattr(phase_cfg, 'uncertainty_max_weight'):
                    # Interpolate between max and min based on episode progress in phase
                    if self.current_phase == 1:
                        phase_start = 0
                    else:
                        prev_phase_cfg = getattr(self, f'phase{self.current_phase-1}_cfg', None)
                        phase_start = prev_phase_cfg.end_episode + self.phase_extensions.get(self.current_phase-1, 0) if prev_phase_cfg else 0
                    phase_end = phase_cfg.end_episode + self.phase_extensions.get(self.current_phase, 0)
                    if phase_end > phase_start:
                        progress = (self.current_episode - phase_start) / (phase_end - phase_start)
                        progress = max(0.0, min(1.0, progress))
                        uncertainty_min = getattr(phase_cfg, 'uncertainty_min_weight', 0.0)
                        target_weight = phase_cfg.uncertainty_max_weight * (1 - progress) + uncertainty_min * progress
                        # Use the minimum of base_weight (from annealing) and target_weight (from phase config)
                        return min(base_weight if base_weight > 0 else phase_cfg.uncertainty_max_weight, target_weight)
                    return phase_cfg.uncertainty_max_weight
                return base_weight
        
        # 100% SR Maintenance Mode: Force disable uncertainty
        if hasattr(self, '_maintenance_100pct_activated') and self._maintenance_100pct_activated:
            if self._agent_cfg.get('maintenance_100pct_uncertainty_disable', True):
                return 0.0
        
        base_weight = super()._current_uncertainty_weight()
        
        # Check for late-phase uncertainty override (GauzeRetrieve-specific)
        late_phase_unc_enabled = self._agent_cfg.get('late_phase_uncertainty_enabled', False)
        late_phase_unc_min_weight = self._agent_cfg.get('late_phase_uncertainty_min_weight', 0.0)
        
        if late_phase_unc_enabled and late_phase_unc_min_weight > 0:
            late_phase_start = self._agent_cfg.get('late_phase_start_episode', 1600)
            if self.current_episode >= late_phase_start:
                # Use minimum uncertainty weight for late phase stability
                # If base_weight is 0 (annealed), use min_weight; otherwise use max of both
                if base_weight == 0.0:
                    return late_phase_unc_min_weight
                else:
                    return max(base_weight, late_phase_unc_min_weight)
        
        return base_weight
    
    def _current_noise_eps(self):
        """Override to disable noise at 100% SR for maintenance mode or use phase-specific noise."""
        # Multi-phase performance: Use phase-specific noise
        if self.use_multi_phase_performance:
            phase_cfg = self._get_current_phase_cfg()
            if phase_cfg and hasattr(phase_cfg, 'noise_eps'):
                return phase_cfg.noise_eps
        
        # 100% SR Maintenance Mode: Disable noise
        if hasattr(self, '_maintenance_100pct_activated') and self._maintenance_100pct_activated:
            if self._agent_cfg.get('maintenance_100pct_noise_disable', True):
                return 0.0
        
        return super()._current_noise_eps()
    
    def get_action(self, state, noise=False):
        """Override to disable noise at 100% SR."""
        # 100% SR Maintenance Mode: Force disable noise
        if hasattr(self, '_maintenance_100pct_activated') and self._maintenance_100pct_activated:
            if self._agent_cfg.get('maintenance_100pct_noise_disable', True):
                noise = False
        
        return super().get_action(state, noise)
    
    def _adjust_learning_rates(self):
        """Adjust learning rates for early phase boost, late phase stability, or multi-phase performance."""
        # Check for Meta-World fine-tuning settings (highest priority)
        metaworld_cfg = None
        if hasattr(self, '_agent_cfg'):
            task_specific = self._agent_cfg.get('task_specific_hyperparameters', {})
            task_key = None
            if 'needle' in self.task_name and 'pick' in self.task_name:
                task_key = 'needle_pick'
            elif 'peg' in self.task_name and 'transfer' in self.task_name:
                task_key = 'peg_transfer'
            elif 'gauze' in self.task_name or 'tissue' in self.task_name:
                task_key = 'gauze_retrieve'
            
            if task_key and task_key in task_specific:
                metaworld_cfg = task_specific[task_key].get('metaworld_finetuning', None)
        
        # Apply Meta-World fine-tuning learning rates if enabled
        if metaworld_cfg and metaworld_cfg.get('enabled', False):
            # Use adaptive warm-up if enabled, otherwise fall back to fixed warmup_episodes
            in_warmup = self._is_in_warmup()
            
            if in_warmup:
                # Warm-up period: use very low learning rates
                warmup_actor_lr = metaworld_cfg.get('phase1_actor_lr', 1e-4) * 0.5  # 50% of phase1 LR
                warmup_critic_lr = metaworld_cfg.get('phase1_critic_lr', 1.5e-4) * 0.5  # 50% of phase1 LR
                for param_group in self.actor_optimizer.param_groups:
                    param_group['lr'] = warmup_actor_lr
                for param_group in self.critic_optimizer.param_groups:
                    param_group['lr'] = warmup_critic_lr
                return
            
            # Phase-based learning rates for Meta-World fine-tuning
            if self.current_episode < 500:
                actor_lr = metaworld_cfg.get('phase1_actor_lr', 2e-4)
                critic_lr = metaworld_cfg.get('phase1_critic_lr', 3e-4)
            elif self.current_episode < 1000:
                actor_lr = metaworld_cfg.get('phase2_actor_lr', 5e-4)
                critic_lr = metaworld_cfg.get('phase2_critic_lr', 7e-4)
            elif self.current_episode < 1500:
                actor_lr = metaworld_cfg.get('phase3_actor_lr', 8e-4)
                critic_lr = metaworld_cfg.get('phase3_critic_lr', 1e-3)
            else:
                actor_lr = metaworld_cfg.get('phase4_actor_lr', 1e-3)
                critic_lr = metaworld_cfg.get('phase4_critic_lr', 1e-3)
            
            for param_group in self.actor_optimizer.param_groups:
                param_group['lr'] = actor_lr
            for param_group in self.critic_optimizer.param_groups:
                param_group['lr'] = critic_lr
            return
        
        # Multi-phase performance: Use phase-specific learning rates
        if self.use_multi_phase_performance:
            phase_cfg = self._get_current_phase_cfg()
            if phase_cfg:
                if hasattr(phase_cfg, 'actor_lr') and phase_cfg.actor_lr is not None:
                    for param_group in self.actor_optimizer.param_groups:
                        param_group['lr'] = phase_cfg.actor_lr
                if hasattr(phase_cfg, 'critic_lr') and phase_cfg.critic_lr is not None:
                    for param_group in self.critic_optimizer.param_groups:
                        param_group['lr'] = phase_cfg.critic_lr
                
                # Phase 4: Apply maintenance mode settings
                if self.current_phase == 4 and hasattr(phase_cfg, 'maintenance_mode') and phase_cfg.maintenance_mode:
                    if hasattr(phase_cfg, 'tau') and phase_cfg.tau is not None:
                        self.soft_target_tau = phase_cfg.tau
                return
        
        # Check for late-phase learning rate reduction (Priority: late phase stability)
        late_phase_start = self._agent_cfg.get('late_phase_start_episode', None)
        late_phase_actor_lr = self._agent_cfg.get('late_phase_actor_lr', None)
        late_phase_critic_lr = self._agent_cfg.get('late_phase_critic_lr', None)
        
        if (late_phase_start is not None and 
            self.current_episode >= late_phase_start and
            (late_phase_actor_lr is not None or late_phase_critic_lr is not None)):
            # Apply late-phase learning rates (reduced for stability)
            if late_phase_actor_lr is not None:
                for param_group in self.actor_optimizer.param_groups:
                    param_group['lr'] = late_phase_actor_lr
            if late_phase_critic_lr is not None:
                for param_group in self.critic_optimizer.param_groups:
                    param_group['lr'] = late_phase_critic_lr
            return
        
        # Early phase boost
        if not self.early_phase1_enabled:
            return
        
        # Check if we're in early phase
        in_early_phase = self.current_episode <= self.early_phase1_cfg.end_episode
        
        if in_early_phase:
            # Apply early phase learning rates
            if self.early_phase1_cfg.actor_lr is not None:
                for param_group in self.actor_optimizer.param_groups:
                    param_group['lr'] = self.early_phase1_cfg.actor_lr
            if self.early_phase1_cfg.critic_lr is not None:
                for param_group in self.critic_optimizer.param_groups:
                    param_group['lr'] = self.early_phase1_cfg.critic_lr
        else:
            # Restore base learning rates
            if hasattr(self, '_agent_cfg'):
                base_actor_lr = self._agent_cfg.get('actor_lr', 1e-3)
                base_critic_lr = self._agent_cfg.get('critic_lr', 1e-3)
            else:
                base_actor_lr = 1e-3
                base_critic_lr = 1e-3
            
            for param_group in self.actor_optimizer.param_groups:
                param_group['lr'] = base_actor_lr
            for param_group in self.critic_optimizer.param_groups:
                param_group['lr'] = base_critic_lr
    
    def _should_use_whitebox(self):
        """
        Config-driven WhiteBox Activation Logic (Refactored)
        
        Activation is determined by:
        1. Task type detection (MetaWorld auto-disabled, SurRoL enabled)
        2. Phase-based gating (Phase 3/4 for SurRoL, config-driven)
        3. Rolling success rate gating
        4. Uncertainty collapse detection
        5. Adaptive activation: enable when uncertainty < threshold AND SR < target
        
        All thresholds and parameters are config-driven (no hardcoding).
        
        Returns:
            - False: WhiteBox should not activate
            - True: WhiteBox should activate with default blend factor
            - float (0.0-1.0): WhiteBox should activate with gradual blend factor (during Phase 2 transition)
        """
        
        # ====================================================================
        # HARD BLOCKER #1: MetaWorld tasks - Auto-disable WhiteBox
        # ====================================================================
        task_name = getattr(self, 'task_name', '')
        if task_name and is_metaworld_task(task_name):
            return False  # Always disabled for MetaWorld tasks
        
        # ====================================================================
        # HARD BLOCKER #2: Global WhiteBox disabled
        # ====================================================================
        if not self.use_whitebox:
            return False
        
        # ====================================================================
        # HARD BLOCKER #3: Maintenance mode (100% SR)
        # ====================================================================
        if hasattr(self, '_maintenance_100pct_activated') and self._maintenance_100pct_activated:
            if self._agent_cfg.get('maintenance_100pct_whitebox_disable', True):
                return False
        
        # ====================================================================
        # HARD BLOCKER #4: Fallback triggered (DEX-only recovery mode)
        # ====================================================================
        if hasattr(self, 'fallback_triggered') and self.fallback_triggered:
            return False
        
        # ====================================================================
        # PHASE-BASED GATING: Phase 1 blocks, Phase 3/4 enable (config-driven)
        # ====================================================================
        if not self.use_phased_training:
            # Non-phased training: Use global setting
            return self.use_whitebox
        
        # Get phase boundaries from config (no hardcoding)
        phased_cfg = self.whitebox_cfg.get('phased_training', AttrDict())
        phase1_end = self.actual_phase1_end if hasattr(self, 'actual_phase1_end') else self.phase1_end_episode
        phase2_end = self.phase2_end_episode
        # Get phase3_end from attribute if available, otherwise from config, otherwise default
        if hasattr(self, 'phase3_end_episode'):
            phase3_end = self.phase3_end_episode
        else:
            phase3_end = phased_cfg.get('phase3_end_episode', phase2_end + 1000)
        
        # Phase 1: Always block WhiteBox (pure exploration)
        if self.current_episode < phase1_end:
            return False
        
        # Phase 2: Gradual transition (if enabled)
        if phase1_end <= self.current_episode < phase2_end:
            # Check if adaptive activation conditions are met
            if self._check_adaptive_activation_conditions():
                # Gradual activation during Phase 2 transition
                transition_episodes = phase2_end - phase1_end
                if transition_episodes > 0:
                    transition_progress = (self.current_episode - phase1_end) / transition_episodes
                    transition_progress = max(0.0, min(1.0, transition_progress))
                    return transition_progress
            return False
        
        # Phase 3/4: Enable based on config and adaptive conditions
        if self.current_episode >= phase2_end:
            # Get phase 3/4 enable flags from config (no hardcoding)
            phased_cfg = self.whitebox_cfg.get('phased_training', AttrDict())
            phase3_enabled = phased_cfg.get('phase3_whitebox_enabled', True)
            phase4_enabled = phased_cfg.get('phase4_whitebox_enabled', True)
            
            # Get phase3_end from config (no hardcoding)
            phase3_end = phased_cfg.get('phase3_end_episode', phase2_end + 1000)  # Default if not set
            
            # Determine current phase (3 or 4)
            is_phase3 = phase2_end <= self.current_episode < phase3_end
            is_phase4 = self.current_episode >= phase3_end
            
            # Check config permission for current phase
            phase_enabled = (is_phase3 and phase3_enabled) or (is_phase4 and phase4_enabled)
            
            if not phase_enabled:
                return False  # Config says disabled for this phase
            
            # Check adaptive activation conditions (rolling SR + uncertainty collapse)
            if self.adaptive_activation_cfg.enabled:
                return self._check_adaptive_activation_conditions()
            else:
                # Adaptive activation disabled - use config permission only
                return phase_enabled
        
        # Default: Don't activate
        return False
    
    def _check_adaptive_activation_conditions(self):
        """
        Check adaptive activation conditions: uncertainty collapse AND SR below target.
        
        Returns:
            bool: True if adaptive conditions allow WhiteBox activation
        """
        if not self.adaptive_activation_cfg.enabled:
            return True  # If adaptive activation disabled, allow by default
        
        # Check minimum evaluations requirement
        if not hasattr(self, 'eval_sr_history') or len(self.eval_sr_history) < self.adaptive_activation_cfg.min_evaluations_for_activation:
            return False  # Not enough evaluations yet
        
        # Get rolling success rate
        rolling_sr = self._get_rolling_success_rate()
        if rolling_sr is None:
            return False  # Not enough data
        
        # Get uncertainty mean
        uncertainty_mean = self._get_uncertainty_mean()
        if uncertainty_mean is None:
            return False  # Not enough uncertainty data
        
        # Adaptive condition: uncertainty collapsed AND SR below target
        uncertainty_collapsed = uncertainty_mean < self.adaptive_activation_cfg.uncertainty_collapse_threshold
        sr_below_target = rolling_sr < self.adaptive_activation_cfg.sr_target
        
        # Also check rolling SR threshold (additional gating)
        sr_below_threshold = rolling_sr < self.adaptive_activation_cfg.rolling_sr_threshold
        
        # Activate if: (uncertainty collapsed AND SR < target) OR (SR < threshold)
        should_activate = (uncertainty_collapsed and sr_below_target) or sr_below_threshold
        
        return should_activate
    
    def _get_rolling_success_rate(self):
        """
        Compute rolling average of evaluation success rate.
        
        Returns:
            float or None: Rolling average SR, or None if insufficient data
        """
        if not hasattr(self, 'eval_sr_history') or len(self.eval_sr_history) == 0:
            return None
        
        window_size = self.adaptive_activation_cfg.rolling_sr_window_size
        window_size = min(window_size, len(self.eval_sr_history))
        
        if window_size == 0:
            return None
        
        recent_srs = self.eval_sr_history[-window_size:]
        return sum(recent_srs) / len(recent_srs)
    
    def _get_uncertainty_mean(self):
        """
        Compute mean uncertainty over recent updates.
        
        Returns:
            float or None: Mean uncertainty, or None if insufficient data
        """
        if not hasattr(self, 'uncertainty_history') or len(self.uncertainty_history) == 0:
            return None
        
        window_size = self.adaptive_activation_cfg.uncertainty_mean_window_size
        window_size = min(window_size, len(self.uncertainty_history))
        
        if window_size == 0:
            return None
        
        recent_uncertainties = self.uncertainty_history[-window_size:]
        return sum(recent_uncertainties) / len(recent_uncertainties)
    
    def _check_adaptive_activation(self):
        """
        Check if adaptive conditions allow WhiteBox activation.
        
        Adaptive activation triggers when:
        1. Agent is struggling (SR below threshold)
        2. Performance drop detected (recent SR drop > threshold)
        3. Minimum activation interval reached (ensure periodic activation)
        
        Safety check: Never activate if it would cause performance to drop below baseline.
        
        Returns:
            bool: True if adaptive conditions allow activation, False otherwise
        """
        should_activate = False
        activation_reason = ""
        
        # ====================================================================
        # CONDITION 1: Agent is struggling (SR below threshold)
        # ====================================================================
        if hasattr(self, 'last_eval_sr') and self.last_eval_sr is not None:
            struggle_threshold = getattr(self.adaptive_whitebox_cfg, 'struggle_sr_threshold', 0.70)
            if self.last_eval_sr < struggle_threshold:
                should_activate = True
                activation_reason = f"struggling (SR={self.last_eval_sr:.1%} < {struggle_threshold:.1%})"
        
        # ====================================================================
        # CONDITION 2: Performance drop detected (rolling eval SR)
        # ====================================================================
        if hasattr(self, 'eval_sr_history') and len(self.eval_sr_history) >= 2:
            recent_drop = self.eval_sr_history[-2] - self.eval_sr_history[-1]
            drop_threshold = getattr(self.adaptive_whitebox_cfg, 'performance_drop_threshold', 0.05)
            if recent_drop > drop_threshold:
                should_activate = True
                activation_reason = f"performance drop ({recent_drop:.1%} > {drop_threshold:.1%})"
        
        # ====================================================================
        # CONDITION 3: Minimum activation interval (ensure periodic activation)
        # ====================================================================
        if hasattr(self.adaptive_whitebox_cfg, 'min_activation_interval'):
            episodes_since_last = self.current_episode - getattr(self.adaptive_whitebox_cfg, 'last_activation_episode', 0)
            if episodes_since_last >= self.adaptive_whitebox_cfg.min_activation_interval:
                should_activate = True
                activation_reason = f"min interval ({episodes_since_last} >= {self.adaptive_whitebox_cfg.min_activation_interval} episodes)"
        
        # ====================================================================
        # SAFETY FALLBACK: Never activate if it would underperform baseline
        # ====================================================================
        if should_activate and hasattr(self, 'baseline_sr') and self.baseline_sr is not None:
            # Check if current SR is significantly below baseline
            if hasattr(self, 'last_eval_sr') and self.last_eval_sr is not None:
                safety_margin = 0.10  # 10% safety margin
                if self.last_eval_sr < (self.baseline_sr - safety_margin):
                    # Current performance is too far below baseline - don't activate
                    # This prevents WhiteBox from making things worse
                    return False
        
        # ====================================================================
        # PERFORMANCE-BASED GATING: Rolling eval SR threshold
        # ====================================================================
        if should_activate and hasattr(self, 'eval_sr_history') and len(self.eval_sr_history) >= 3:
            # Use rolling average of last 3 evaluations
            rolling_avg_sr = sum(self.eval_sr_history[-3:]) / len(self.eval_sr_history[-3:])
            # Don't activate if rolling average is too high (agent is doing well)
            high_performance_threshold = 0.90  # Don't activate if rolling SR > 90%
            if rolling_avg_sr > high_performance_threshold:
                # Agent is performing well - don't activate WhiteBox
                return False
        
        # ====================================================================
        # LOG ACTIVATION (if triggered)
        # ====================================================================
        if should_activate:
            self.adaptive_whitebox_cfg.last_activation_episode = self.current_episode
            if activation_reason and self.current_episode % 100 == 0:  # Log occasionally
                print(f"[WhiteBox] Adaptive activation at episode {self.current_episode}: {activation_reason}")
            return True
        
        return False
    
    def _get_rolling_eval_sr(self):
        """
        Compute rolling average of evaluation success rate.
        
        Uses the last N evaluations (configured by rolling_window_size, default 5).
        Returns None if insufficient data.
        
        Returns:
            float or None: Rolling average SR, or None if insufficient evaluations
        """
        if not hasattr(self, 'eval_sr_history') or len(self.eval_sr_history) == 0:
            return None
        
        window_size = getattr(self.performance_gating_cfg, 'rolling_window_size', 5)
        window_size = min(window_size, len(self.eval_sr_history))
        
        if window_size == 0:
            return None
        
        recent_srs = self.eval_sr_history[-window_size:]
        return sum(recent_srs) / len(recent_srs)
    
    def _get_dex_baseline_sr(self):
        """
        Get DEX baseline SR for current task.
        
        Priority order:
        1. Explicitly configured dex_baseline_sr (from config)
        2. Phase 1 baseline_sr (stored at end of Phase 1)
        3. None (if neither available)
        
        Returns:
            float or None: DEX baseline SR, or None if not available
        """
        # First, check if explicitly configured
        if (hasattr(self.performance_gating_cfg, 'dex_baseline_sr') and 
            self.performance_gating_cfg.dex_baseline_sr is not None):
            return float(self.performance_gating_cfg.dex_baseline_sr)
        
        # Fallback to Phase 1 baseline
        if hasattr(self, 'baseline_sr') and self.baseline_sr is not None:
            return float(self.baseline_sr)
        
        return None
    
    def _compute_performance_based_blend_adjustment(self, base_blend_factor):
        """
        Compute performance-based blend factor adjustment.
        
        Compares rolling eval SR against DEX baseline SR:
        - If current SR < (baseline SR - tolerance): Gradually reduce blend toward zero
        - If current SR >= baseline SR: Allow blend to increase up to cap
        
        This is task-agnostic and uses stored baseline metrics.
        
        Args:
            base_blend_factor: Base blend factor from config/phase settings
            
        Returns:
            float: Adjusted blend factor (0.0 to base_blend_factor * max_blend_factor)
        """
        if not getattr(self.performance_gating_cfg, 'enabled', True):
            return base_blend_factor
        
        # Get rolling average SR
        rolling_sr = self._get_rolling_eval_sr()
        if rolling_sr is None:
            # Not enough data - use base blend factor
            return base_blend_factor
        
        # Get DEX baseline SR
        baseline_sr = self._get_dex_baseline_sr()
        if baseline_sr is None:
            # No baseline available - use base blend factor
            return base_blend_factor
        
        tolerance = getattr(self.performance_gating_cfg, 'tolerance', 0.05)
        min_blend = getattr(self.performance_gating_cfg, 'min_blend_factor', 0.0)
        max_blend_mult = getattr(self.performance_gating_cfg, 'max_blend_factor', 1.0)
        reduction_rate = getattr(self.performance_gating_cfg, 'blend_reduction_rate', 0.1)
        increase_rate = getattr(self.performance_gating_cfg, 'blend_increase_rate', 0.05)
        
        # Compute performance gap
        performance_gap = rolling_sr - baseline_sr
        
        # Case 1: Current SR < (baseline SR - tolerance) - Reduce blend
        if rolling_sr < (baseline_sr - tolerance):
            # Gradually reduce blend adjustment
            self.current_blend_adjustment = max(
                min_blend,
                self.current_blend_adjustment - reduction_rate
            )
            
            # Log suppression if blend is significantly reduced
            if self.current_blend_adjustment < 0.5 and self.current_episode % 50 == 0:
                print(f"[WhiteBox] Performance-based suppression: rolling SR {rolling_sr:.2%} < baseline {baseline_sr:.2%} - tolerance {tolerance:.2%}")
                print(f"[WhiteBox] Blend factor reduced: {base_blend_factor:.4f} → {base_blend_factor * self.current_blend_adjustment:.4f} (adjustment: {self.current_blend_adjustment:.2%})")
            
            adjusted_blend = base_blend_factor * self.current_blend_adjustment
            return max(adjusted_blend, base_blend_factor * min_blend)
        
        # Case 2: Current SR >= baseline SR - Allow/increase blend
        elif rolling_sr >= baseline_sr:
            # Gradually increase blend adjustment up to max
            self.current_blend_adjustment = min(
                max_blend_mult,
                self.current_blend_adjustment + increase_rate
            )
            
            adjusted_blend = base_blend_factor * self.current_blend_adjustment
            return min(adjusted_blend, base_blend_factor * max_blend_mult)
        
        # Case 3: Within tolerance range - Maintain current adjustment
        else:
            # Keep current adjustment (no change)
            adjusted_blend = base_blend_factor * self.current_blend_adjustment
            return adjusted_blend
    
    def _get_current_whitebox_blend(self, whitebox_activation):
        """
        Unified blend factor computation - SINGLE SOURCE OF TRUTH.
        
        Resolves all blend factor conflicts by computing a single value from:
        1. Progressive blend scheduler (Phase 3/4)
        2. Task-specific blend factor
        3. Global default blend factor
        4. Performance-based adjustment
        
        Args:
            whitebox_activation: Activation value from _should_use_whitebox() (bool or float)
            
        Returns:
            float: Final blend factor (0.0 to max_blend)
        """
        # If WhiteBox is not activated, return 0.0
        if not whitebox_activation:
            return 0.0
        
        # Get base blend from progressive scheduler or fallback sources
        base_blend = self._get_progressive_blend_factor()
        
        # Apply performance-based adjustment if enabled
        if getattr(self.performance_gating_cfg, 'enabled', True):
            base_blend = self._compute_performance_based_blend_adjustment(base_blend)
        
        # Get max_blend cap (task-specific or global)
        max_blend = self._get_max_blend_cap()
        final_blend = min(base_blend, max_blend)
        
        # Ensure non-negative
        return max(0.0, final_blend)
    
    def _get_max_blend_cap(self):
        """
        Get maximum blend cap (task-specific or global).
        
        Returns:
            float: Maximum blend factor cap
        """
        # Check task-specific max blend
        task_specific_max = self.whitebox_cfg.get('task_specific_max_blend', {})
        task_name_normalized = self.task_name.lower().replace('-', '_').replace(' ', '_')
        
        if task_name_normalized in task_specific_max:
            return float(task_specific_max[task_name_normalized])
        
        # Try partial match
        for key, max_blend in task_specific_max.items():
            if key in task_name_normalized or task_name_normalized in key:
                return float(max_blend)
        
        # Fallback to global max_blend
        return getattr(self.whitebox_cfg, 'max_blend', 1.0)
    
    def _get_progressive_blend_factor(self):
        """
        Progressive blend scheduler for Phase 3/4.
        
        Computes blend factor based on:
        1. Phase progress (linear interpolation through Phase 3)
        2. Uncertainty decay (uncertainty_mean decreasing)
        3. Success rate plateau (SR stabilizing)
        
        All parameters come from config.
        
        Returns:
            float: Base blend factor (before performance adjustment)
        """
        # Get blend scheduler config
        scheduler_cfg = getattr(self.whitebox_cfg, 'blend_scheduler', AttrDict())
        enabled = scheduler_cfg.get('enabled', True)
        
        if not enabled:
            # Fallback to legacy blend factor resolution
            return self._get_legacy_blend_factor()
        
        # Get phase boundaries
        phased_cfg = self.whitebox_cfg.get('phased_training', AttrDict())
        phase2_end = phased_cfg.get('phase2_end_episode', 1200)
        phase3_end = phased_cfg.get('phase3_end_episode', 2500)
        
        # Check if we're in Phase 3 or 4
        is_phase3 = phase2_end <= self.current_episode < phase3_end
        is_phase4 = self.current_episode >= phase3_end
        
        if not (is_phase3 or is_phase4):
            # Before Phase 3: use minimal blend or zero
            return scheduler_cfg.get('pre_phase3_blend', 0.0)
        
        # Get scheduler parameters
        min_blend = scheduler_cfg.get('min_blend', 0.01)
        max_blend = scheduler_cfg.get('max_blend', 0.18)
        phase_progress_weight = scheduler_cfg.get('phase_progress_weight', 0.4)
        uncertainty_decay_weight = scheduler_cfg.get('uncertainty_decay_weight', 0.3)
        sr_plateau_weight = scheduler_cfg.get('sr_plateau_weight', 0.3)
        
        # Normalize weights
        total_weight = phase_progress_weight + uncertainty_decay_weight + sr_plateau_weight
        if total_weight > 0:
            phase_progress_weight /= total_weight
            uncertainty_decay_weight /= total_weight
            sr_plateau_weight /= total_weight
        
        # 1. Phase progress component (0.0 to 1.0)
        if is_phase3:
            phase_progress = (self.current_episode - phase2_end) / (phase3_end - phase2_end)
            phase_progress = max(0.0, min(1.0, phase_progress))
        else:  # Phase 4
            phase_progress = 1.0  # Full progress in Phase 4
        
        # 2. Uncertainty decay component (0.0 to 1.0)
        uncertainty_component = 0.0
        uncertainty_mean = self._get_uncertainty_mean()
        if uncertainty_mean is not None:
            # Get initial uncertainty (from early Phase 3 or config)
            initial_uncertainty = scheduler_cfg.get('initial_uncertainty', 0.5)
            target_uncertainty = scheduler_cfg.get('target_uncertainty', 0.05)
            
            # Normalize uncertainty decay: 1.0 when uncertainty is low, 0.0 when high
            if initial_uncertainty > target_uncertainty:
                uncertainty_component = 1.0 - (uncertainty_mean - target_uncertainty) / (initial_uncertainty - target_uncertainty)
                uncertainty_component = max(0.0, min(1.0, uncertainty_component))
            else:
                uncertainty_component = 1.0 if uncertainty_mean <= target_uncertainty else 0.0
        else:
            # No uncertainty data: use phase progress as proxy
            uncertainty_component = phase_progress
        
        # 3. Success rate plateau component (0.0 to 1.0)
        sr_plateau_component = 0.0
        rolling_sr = self._get_rolling_success_rate()
        if rolling_sr is not None and hasattr(self, 'eval_sr_history') and len(self.eval_sr_history) >= 3:
            # Check if SR is plateauing (low variance in recent evaluations)
            recent_srs = self.eval_sr_history[-3:]
            sr_variance = np.var(recent_srs)
            plateau_threshold = scheduler_cfg.get('sr_plateau_threshold', 0.01)  # Variance threshold
            
            # Also check if SR is above minimum threshold
            sr_min_threshold = scheduler_cfg.get('sr_min_threshold', 0.70)
            
            if rolling_sr >= sr_min_threshold:
                # SR is good: plateau component increases as variance decreases
                if sr_variance <= plateau_threshold:
                    sr_plateau_component = 1.0  # Fully plateaued
                else:
                    # Partial plateau: inverse relationship with variance
                    sr_plateau_component = max(0.0, 1.0 - (sr_variance / plateau_threshold))
            else:
                # SR below threshold: no plateau component
                sr_plateau_component = 0.0
        else:
            # Not enough SR data: use phase progress as proxy
            sr_plateau_component = phase_progress * 0.5  # Conservative
        
        # Combine components with weights
        combined_progress = (
            phase_progress_weight * phase_progress +
            uncertainty_decay_weight * uncertainty_component +
            sr_plateau_weight * sr_plateau_component
        )
        
        # Interpolate from min_blend to max_blend
        blend_factor = min_blend + (max_blend - min_blend) * combined_progress
        
        # Apply smoothing if configured
        if scheduler_cfg.get('smoothing_enabled', True):
            smoothing_factor = scheduler_cfg.get('smoothing_factor', 0.1)
            if not hasattr(self, '_previous_blend_factor'):
                self._previous_blend_factor = min_blend
            blend_factor = (1.0 - smoothing_factor) * blend_factor + smoothing_factor * self._previous_blend_factor
            self._previous_blend_factor = blend_factor
        
        return blend_factor
    
    def _get_legacy_blend_factor(self):
        """
        Legacy blend factor resolution (fallback when scheduler disabled).
        
        Resolution order:
        1. Task-specific blend from task_specific_phased_training
        2. Task-specific blend from task_specific_blend_factor
        3. Global default blend_factor
        
        Returns:
            float: Base blend factor
        """
        # Check task-specific phased training blend
        if self.use_phased_training:
            task_specific_phased = self.whitebox_cfg.get('task_specific_phased_training', {})
            task_name_normalized = self.task_name.lower().replace('-', '_').replace(' ', '_')
            
            # Try exact match first
            task_phase_cfg = task_specific_phased.get(task_name_normalized, {})
            if not task_phase_cfg:
                # Try partial match
                for key, cfg in task_specific_phased.items():
                    if key in task_name_normalized or task_name_normalized in key:
                        task_phase_cfg = cfg
                        break
            
            if task_phase_cfg and 'blend_factor' in task_phase_cfg:
                return float(task_phase_cfg['blend_factor'])
        
        # Check task-specific blend factor
        task_specific_blend = self.whitebox_cfg.get('task_specific_blend_factor', {})
        task_name_normalized = self.task_name.lower().replace('-', '_').replace(' ', '_')
        
        if task_name_normalized in task_specific_blend:
            return float(task_specific_blend[task_name_normalized])
        
        # Try partial match
        for key, blend in task_specific_blend.items():
            if key in task_name_normalized or task_name_normalized in key:
                return float(blend)
        
        # Fallback to global default
        return self.blend_factor
    
    def _check_adaptive_warmup_complete(self):
        """
        Check if adaptive warm-up should end based on:
        1. Observation normalizer stability
        2. Critic TD error variance
        
        Returns:
            bool: True if warm-up should end, False otherwise
        """
        if not self._warmup_cfg.enabled:
            return True  # If disabled, consider warm-up complete immediately
        
        # Check minimum episodes requirement
        if self.current_episode < self._warmup_cfg.min_episodes:
            return False
        
        # Check maximum episodes cap
        if self.current_episode >= self._warmup_cfg.max_episodes:
            return True
        
        # Check observation normalizer stability
        obs_norm_stable = False
        if len(self._obs_norm_history) >= self._warmup_cfg.obs_norm_stability_window:
            # Get recent observation norm statistics
            recent_norms = self._obs_norm_history[-self._warmup_cfg.obs_norm_stability_window:]
            # Compute variance of mean values
            mean_values = [n['mean_norm'] for n in recent_norms]
            mean_variance = np.var(mean_values) if len(mean_values) > 1 else float('inf')
            obs_norm_stable = mean_variance < self._warmup_cfg.obs_norm_variance_threshold
        
        # Check TD error variance
        td_error_stable = False
        if len(self._td_error_history) >= self._warmup_cfg.td_error_variance_window:
            # Get recent TD errors
            recent_td_errors = self._td_error_history[-self._warmup_cfg.td_error_variance_window:]
            td_error_variance = np.var(recent_td_errors) if len(recent_td_errors) > 1 else float('inf')
            td_error_stable = td_error_variance < self._warmup_cfg.td_error_variance_threshold
        
        # Warm-up ends when both conditions are met
        return obs_norm_stable and td_error_stable
    
    def _is_in_warmup(self):
        """
        Check if currently in warm-up period.
        
        Returns:
            bool: True if in warm-up, False otherwise
        """
        if self._warmup_complete:
            return False
        
        if not self._warmup_cfg.enabled:
            return False
        
        # Check if warm-up should end
        if self._check_adaptive_warmup_complete():
            self._warmup_complete = True
            self._warmup_active = False
            if self.current_episode > 0:
                print(f"[Adaptive Warm-up] Completed at episode {self.current_episode}")
            return False
        
        # Check if we should start warm-up (only if metaworld finetuning is enabled)
        if not self._warmup_active:
            metaworld_cfg = None
            if hasattr(self, '_agent_cfg'):
                task_specific = self._agent_cfg.get('task_specific_hyperparameters', {})
                task_name = getattr(self, 'task_name', '').lower().replace('-', '_').replace(' ', '_')
                for task_key, task_cfg in task_specific.items():
                    if task_key in task_name or task_name in task_key:
                        mw_cfg = task_cfg.get('metaworld_finetuning', {})
                        if mw_cfg and isinstance(mw_cfg, dict) and mw_cfg.get('enabled', False):
                            metaworld_cfg = mw_cfg
                            break
            
            if metaworld_cfg:
                self._warmup_active = True
                if self.current_episode == 0:
                    print(f"[Adaptive Warm-up] Started (min={self._warmup_cfg.min_episodes}, max={self._warmup_cfg.max_episodes} episodes)")
        
        return self._warmup_active
    
    def _should_use_uncertainty(self):
        """Check if uncertainty exploration should be enabled based on current phase, performance gating, fallback status, and 100% SR maintenance."""
        # Disable uncertainty during adaptive warm-up
        if self._is_in_warmup() and self._warmup_cfg.disable_uncertainty_during_warmup:
            return False
        
        # 100% SR Maintenance Mode: Disable uncertainty if maintenance mode is active
        if hasattr(self, '_maintenance_100pct_activated') and self._maintenance_100pct_activated:
            if self._agent_cfg.get('maintenance_100pct_uncertainty_disable', True):
                return False
        
        # Performance-based cutoff: Disable at 85% SR (moderate threshold for 80% target)
        uncertainty_performance_cutoff = self._agent_cfg.get('uncertainty_performance_cutoff_sr', 0.85)
        if hasattr(self, 'last_eval_sr') and self.last_eval_sr >= uncertainty_performance_cutoff:
            self.uncertainty_disabled_by_performance = True
            return False
        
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
        
        # Phase 3+ (1100+): Check for late-phase uncertainty override (GauzeRetrieve-specific)
        late_phase_unc_enabled = self._agent_cfg.get('late_phase_uncertainty_enabled', False)
        late_phase_unc_min_weight = self._agent_cfg.get('late_phase_uncertainty_min_weight', 0.0)
        
        if late_phase_unc_enabled and late_phase_unc_min_weight > 0:
            # Keep uncertainty enabled in late phase for stability (GauzeRetrieve)
            late_phase_start = self._agent_cfg.get('late_phase_start_episode', 1600)
            if self.current_episode >= late_phase_start:
                # Use minimum uncertainty weight for late phase stability
                return True
        
        # Re-enable if drop detected (Priority 3: drop recovery)
        if self.drop_detection_enabled and hasattr(self, 'eval_sr_history') and len(self.eval_sr_history) >= 2:
            recent_drop = self.eval_sr_history[-2] - self.eval_sr_history[-1]
            if recent_drop > self.drop_threshold:
                # Re-enable uncertainty to recover from drop
                return True
        
        return False
    
    def update_eval_success_rate(self, eval_sr):
        """Override to update physics guidance with evaluation SR for adaptive weight, fallback detection, drop recovery, and 100% SR maintenance."""
        # Call parent method first
        super().update_eval_success_rate(eval_sr)
        
        # Update current phase if using multi-phase performance
        if self.use_multi_phase_performance:
            self._update_current_phase()
            
            # Phase 4: Activate maintenance mode if SR >= 100%
            if self.current_phase == 4:
                phase_cfg = self.phase4_cfg
                if (hasattr(phase_cfg, 'maintenance_mode') and phase_cfg.maintenance_mode and
                    eval_sr >= phase_cfg.target_sr and
                    not hasattr(self, '_maintenance_100pct_activated')):
                    self._maintenance_100pct_activated = True
                    print(f"[Multi-Phase] Phase 4 maintenance mode activated at episode {self.current_episode} (SR={eval_sr:.1%})")
        
        # Update physics guidance for adaptive weight
        if self.use_whitebox and self.physics_guidance is not None:
            self.physics_guidance.set_eval_sr(eval_sr)
        
        # 100% SR Maintenance Mode: Activate when SR reaches 100% and episode >= 1000
        maintenance_100pct_sr_threshold = self._agent_cfg.get('maintenance_100pct_sr_threshold', 1.0)
        maintenance_100pct_start_episode = self._agent_cfg.get('maintenance_100pct_start_episode', 1000)
        
        if (eval_sr >= maintenance_100pct_sr_threshold and 
            self.current_episode >= maintenance_100pct_start_episode and
            not hasattr(self, '_maintenance_100pct_activated')):
            # Activate maintenance mode
            self._maintenance_100pct_activated = True
            print(f"[Maintenance Mode] 100% SR reached at episode {self.current_episode}. Activating maintenance mode.")
            
            # Disable uncertainty completely
            if self._agent_cfg.get('maintenance_100pct_uncertainty_disable', True):
                self.uncertainty_disabled_by_performance = True
                print("[Maintenance Mode] Uncertainty exploration disabled.")
            
            # Disable WhiteBox
            if self._agent_cfg.get('maintenance_100pct_whitebox_disable', True):
                self._maintenance_whitebox_disabled = True
                print("[Maintenance Mode] WhiteBox disabled to prevent interference.")
            
            # Reduce learning rates to 10%
            if self._agent_cfg.get('maintenance_100pct_lr_reduction', 0.1):
                lr_reduction = self._agent_cfg.get('maintenance_100pct_lr_reduction', 0.1)
                for param_group in self.actor_optimizer.param_groups:
                    original_lr = param_group['lr']
                    param_group['lr'] = original_lr * lr_reduction
                    print(f"[Maintenance Mode] Actor LR reduced: {original_lr:.6f} → {param_group['lr']:.6f}")
                for param_group in self.critic_optimizer.param_groups:
                    original_lr = param_group['lr']
                    param_group['lr'] = original_lr * lr_reduction
                    print(f"[Maintenance Mode] Critic LR reduced: {original_lr:.6f} → {param_group['lr']:.6f}")
            
            # Reduce target network update rate (tau)
            if self._agent_cfg.get('maintenance_100pct_tau_reduction', 0.001):
                new_tau = self._agent_cfg.get('maintenance_100pct_tau_reduction', 0.001)
                self.soft_target_tau = new_tau
                print(f"[Maintenance Mode] Target network tau reduced: {self.soft_target_tau:.6f}")
            
            # Reduce update frequency for stability
            if self._agent_cfg.get('maintenance_100pct_update_epoch', None):
                new_update_epoch = self._agent_cfg.get('maintenance_100pct_update_epoch', 20)
                self.update_epoch = new_update_epoch
                print(f"[Maintenance Mode] Update epoch reduced: {self._original_update_epoch} → {self.update_epoch}")
        
        # Maintain 100% SR: Keep maintenance mode active if SR >= 100%
        if hasattr(self, '_maintenance_100pct_activated') and eval_sr >= maintenance_100pct_sr_threshold:
            # Ensure uncertainty stays disabled
            if self._agent_cfg.get('maintenance_100pct_uncertainty_disable', True):
                self.uncertainty_disabled_by_performance = True
            
            # Ensure WhiteBox stays disabled
            if self._agent_cfg.get('maintenance_100pct_whitebox_disable', True):
                self._maintenance_whitebox_disabled = True
        
        # Priority 3: Drop detection and recovery (re-enable uncertainty if drop detected)
        if self.drop_detection_enabled and hasattr(self, 'eval_sr_history') and len(self.eval_sr_history) >= 2:
            recent_drop = self.eval_sr_history[-2] - self.eval_sr_history[-1]
            if recent_drop > self.drop_threshold:
                print(f"[Drop Detection] Performance drop detected: {recent_drop:.2%} > threshold {self.drop_threshold:.2%}")
                if self.uncertainty_re_enable_on_drop and hasattr(self, 'uncertainty_disabled_by_performance'):
                    # Re-enable uncertainty to recover from drop
                    self.uncertainty_disabled_by_performance = False
                    print(f"[Drop Recovery] Re-enabled uncertainty exploration to recover from drop")
                    # Temporarily increase uncertainty weight to help recovery
                    if hasattr(self, 'unc_cfg'):
                        original_max = self.unc_cfg.max_weight
                        # Boost uncertainty temporarily (50% increase)
                        self.unc_cfg.max_weight = min(0.25, original_max * 1.5)
                        print(f"[Drop Recovery] Temporarily increased uncertainty: {original_max:.2%} → {self.unc_cfg.max_weight:.2%}")
        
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
                # Also set as DEX baseline for performance gating if not already set
                if (hasattr(self.performance_gating_cfg, 'dex_baseline_sr') and 
                    self.performance_gating_cfg.dex_baseline_sr is None):
                    self.performance_gating_cfg.dex_baseline_sr = eval_sr
                    print(f"[Performance Gating] DEX baseline SR set to {eval_sr:.2%} for performance-based gating")
            
            # Track eval SR history for performance-based gating (always track, not just during transition)
            # This enables rolling average computation for performance gating
            if not hasattr(self, 'eval_sr_history'):
                self.eval_sr_history = []
            self.eval_sr_history.append(eval_sr)
            # Keep last N evaluations (use rolling_window_size + some buffer)
            max_history_size = getattr(self.performance_gating_cfg, 'rolling_window_size', 5) + 2
            if len(self.eval_sr_history) > max_history_size:
                self.eval_sr_history.pop(0)
            
            # Monitor during transition period and Phase 3
            if (phase1_end <= self.current_episode < self.phase3_end_episode and 
                self.baseline_sr is not None):
                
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
        # Disable WhiteBox during adaptive warm-up
        if self._is_in_warmup() and self._warmup_cfg.disable_whitebox_during_warmup:
            whitebox_activation = False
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
                                # ====================================================================
                                # SINGLE SOURCE OF TRUTH: Get blend factor from unified function
                                # ====================================================================
                                # All WhiteBox corrections MUST use _get_current_whitebox_blend() to ensure
                                # consistency. This function handles all blend factor resolution logic:
                                # - Performance-gated scaling
                                # - Phase-based schedule
                                # - Task-level max blend cap
                                # - Global default as fallback
                                # DO NOT read blend_factor directly or implement scattered blend logic here.
                                current_blend = self._get_current_whitebox_blend(whitebox_activation)
                                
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
        
        # IMPORTANT: Return the corrected action (if WhiteBox was applied) or original action (if not).
        # This action will be:
        # 1) Executed in the environment (env.step(action))
        # 2) Stored in the replay buffer (as the executed action)
        # The replay buffer must contain the actual executed actions, not pre-correction policy actions,
        # because rewards and next states correspond to the executed actions.
        return action
    
    def update_critic(self, obs, action, reward, next_obs, next_obs_demo, next_action_demo):
        """Override to add physics guidance bonus to Q-values and gradient clipping for stability."""
        # Check if uncertainty should be used (for phased training)
        if self.use_phased_training:
            original_use_uncertainty = self.use_uncertainty
            self.use_uncertainty = self._should_use_uncertainty()
        
        # Call parent update_critic (gradient clipping is already added in parent)
        metrics = super().update_critic(obs, action, reward, next_obs, next_obs_demo, next_action_demo)
        
        # Track TD error for adaptive warm-up
        if self._warmup_cfg.enabled and 'critic_loss' in metrics:
            # Use critic_loss as proxy for TD error (MSE loss approximates TD error magnitude)
            td_error_estimate = np.sqrt(metrics['critic_loss'])  # Approximate TD error from MSE loss
            self._td_error_history.append(td_error_estimate)
            # Keep only recent history
            max_history = max(self._warmup_cfg.td_error_variance_window, 50)
            if len(self._td_error_history) > max_history:
                self._td_error_history.pop(0)
        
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
        
        # ====================================================================
        # CONFLICT-AWARE SCALING: Mitigate conflicts between exploration and imitation
        # ====================================================================
        # Get base weights (before conflict scaling)
        base_aux_weight = self._current_aux_weight()
        base_uncertainty_weight = self._current_uncertainty_weight() if self.use_uncertainty else 0.0
        
        # Apply conflict-aware scaling to prevent conflicts when both are high
        # This smoothly reduces one when the other is high, preventing instability
        # CONFLICT MITIGATION: When both uncertainty (exploration) and demo guidance (imitation)
        # are high, they pull the policy in opposite directions. This scaling function smoothly
        # reduces one when the other is high, ensuring stable learning without hard thresholds.
        scaled_uncertainty_weight, scaled_aux_weight = self._apply_conflict_aware_scaling(
            base_uncertainty_weight, base_aux_weight
        )
        
        # Base actor loss with scaled demo weight
        actor_loss = -(Q_out + scaled_aux_weight * act_dist).mean()
        actor_loss += action_out.pow(2).mean()

        # Add uncertainty regularization (from BlackDROPS) with scaled uncertainty weight
        # Use phased uncertainty setting
        if self.use_uncertainty:
            w = scaled_uncertainty_weight
            if w > 0.0:
                # Get raw uncertainty
                raw_uncertainty = self._estimate_uncertainty(obs)
                
                # Track uncertainty mean for adaptive WhiteBox activation
                if hasattr(self, 'uncertainty_history'):
                    uncertainty_mean_batch = raw_uncertainty.mean().item()
                    self.uncertainty_history.append(uncertainty_mean_batch)
                    # Maintain window size (remove oldest if exceeds window)
                    window_size = self.adaptive_activation_cfg.uncertainty_mean_window_size
                    if len(self.uncertainty_history) > window_size:
                        self.uncertainty_history.pop(0)
                    # Update current mean
                    self.uncertainty_mean = sum(self.uncertainty_history) / len(self.uncertainty_history)
                
                # Use raw threshold on raw uncertainty to identify uncertain states
                uncertain_mask = raw_uncertainty > self.uncertainty_threshold
                if uncertain_mask.any():
                    # Normalize uncertainty using running mean/std: (u - mean) / (std + eps), clipped to [-1, 1]
                    # NOTE: Normalized uncertainty is used ONLY in actor loss for exploration regularization
                    normalized_uncertainty = self._normalize_uncertainty(raw_uncertainty)
                    # Use normalized uncertainty (in [-1, 1]) for regularization
                    # Scale by absolute value to maintain exploration direction
                    reg = (action_out[uncertain_mask] ** 2).mean() * (0.5 * w * torch.abs(normalized_uncertainty[uncertain_mask]).mean())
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
            correction_deltas = []  # Store correction deltas for residual learning loss
            residual_loss_value = 0.0  # Initialize for metrics
            
            try:
                for i in range(len(action_np)):
                    is_valid, corrected_action, violation_info = self.physics_guidance.validate_action(obs_np[i], action_np[i])
                    
                    # Compute correction delta = corrected_action - original_action
                    # This delta represents what WhiteBox is correcting in the policy action
                    # In Phase 3, we add a residual learning loss to encourage the policy to learn
                    # from these corrections, gradually reducing the need for WhiteBox intervention
                    if not is_valid and hasattr(self, 'current_phase') and self.current_phase == 3:
                        # Compute delta: what WhiteBox is correcting
                        original_action = action_np[i]
                        delta = corrected_action - original_action
                        correction_deltas.append(delta)
                    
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
            
            # Phase 3: Residual learning from physics corrections
            # This encourages the policy to learn from WhiteBox corrections, gradually reducing
            # the correction delta over time. The idea is that if WhiteBox is correcting actions
            # in a consistent way, the policy should learn to produce actions that require less
            # correction, enabling a smooth transition from guided learning to autonomous operation.
            # This is a form of residual learning: the policy learns the residual (correction)
            # that WhiteBox applies, eventually incorporating it into the policy itself.
            if (hasattr(self, 'current_phase') and self.current_phase == 3 and 
                len(correction_deltas) > 0 and self.physics_guidance is not None):
                # Convert deltas to tensor and compute loss
                # We want to minimize the magnitude of corrections needed
                correction_deltas_tensor = torch.tensor(
                    np.array(correction_deltas), 
                    dtype=action_out.dtype, 
                    device=action_out.device
                )
                
                # Residual learning loss: minimize the correction delta
                # This encourages the policy to produce actions that require less correction
                # The loss is the mean squared magnitude of correction deltas
                residual_loss = (correction_deltas_tensor ** 2).mean()
                
                # Apply small weight to residual loss (should be gentle to not interfere with main learning)
                # The weight should be small enough to guide learning without dominating the actor loss
                residual_weight = getattr(self.physics_guidance, 'residual_learning_weight', 0.01)
                actor_loss += residual_weight * residual_loss
                
                # Store residual loss for metrics (will be added to metrics dict below)
                residual_loss_value = residual_loss.item()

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
            # Track both base and scaled uncertainty weights for monitoring conflict scaling
            metrics['uncertainty_weight'] = base_uncertainty_weight
            metrics['uncertainty_weight_scaled'] = scaled_uncertainty_weight
        
        # Track both base and scaled demo weights for monitoring conflict scaling
        metrics['aux_weight'] = base_aux_weight
        metrics['aux_weight_scaled'] = scaled_aux_weight
        # Track if conflict scaling was applied (for debugging)
        conflict_applied = (abs(base_aux_weight - scaled_aux_weight) > 1e-6 or 
                           abs(base_uncertainty_weight - scaled_uncertainty_weight) > 1e-6)
        metrics['conflict_scaling_applied'] = 1.0 if conflict_applied else 0.0
        
        if self.use_whitebox and self.physics_guidance is not None:
            metrics['physics_penalty'] = physics_penalty if 'physics_penalty' in locals() else 0.0
            # Track residual learning loss in Phase 3
            if (hasattr(self, 'current_phase') and self.current_phase == 3):
                metrics['residual_learning_loss'] = residual_loss_value if 'residual_loss_value' in locals() else 0.0
                metrics['correction_delta_mean'] = np.mean([np.linalg.norm(d) for d in correction_deltas]) if 'correction_deltas' in locals() and len(correction_deltas) > 0 else 0.0
        
        return metrics
    
    def update(self, replay_buffer, demo_buffer):
        """Override to update physics guidance statistics and handle adaptive warm-up."""
        # Check if in adaptive warm-up
        in_warmup = self._is_in_warmup()
        
        # Apply warm-up period: reduce update frequency (if adaptive warm-up is enabled)
        original_update_epoch = self.update_epoch
        if in_warmup:
            # Get warmup_update_epoch from config if available
            warmup_update_epoch = None
            if hasattr(self, '_agent_cfg'):
                task_specific = self._agent_cfg.get('task_specific_hyperparameters', {})
                task_name = getattr(self, 'task_name', '').lower().replace('-', '_').replace(' ', '_')
                for task_key, task_cfg in task_specific.items():
                    if task_key in task_name or task_name in task_key:
                        mw_cfg = task_cfg.get('metaworld_finetuning', {})
                        if mw_cfg and isinstance(mw_cfg, dict) and mw_cfg.get('enabled', False):
                            warmup_update_epoch = mw_cfg.get('warmup_update_epoch', None)
                            break
            
            if warmup_update_epoch is not None:
                self.update_epoch = warmup_update_epoch
            else:
                self.update_epoch = max(1, self.update_epoch // 4)  # Reduce to 25% of normal
        
        # Call parent update
        metrics = super().update(replay_buffer, demo_buffer)
        
        # Restore original update_epoch after warm-up
        if in_warmup:
            self.update_epoch = original_update_epoch
        
        # Add whitebox statistics to metrics
        if self.use_whitebox:
            metrics['whitebox_physics_validated'] = self.whitebox_stats['n_physics_validated']
            metrics['whitebox_physics_corrected'] = self.whitebox_stats['n_physics_corrected']
            if self.task_physics is not None:
                metrics['whitebox_task_validated'] = self.whitebox_stats['n_task_validated']
                metrics['whitebox_task_corrected'] = self.whitebox_stats['n_task_corrected']
        
        return metrics
    
    def update_normalizer(self, episode_batch):
        """Override to track observation normalizer stability for adaptive warm-up."""
        # Call parent update_normalizer
        super().update_normalizer(episode_batch)
        
        # Track observation normalizer stability for adaptive warm-up
        if self._warmup_cfg.enabled and hasattr(self, 'o_norm'):
            # Compute norm of mean and std (stability metric)
            mean_norm = np.linalg.norm(self.o_norm.mean) if hasattr(self.o_norm, 'mean') else 0.0
            std_norm = np.linalg.norm(self.o_norm.std) if hasattr(self.o_norm, 'std') else 1.0
            
            self._obs_norm_history.append({
                'mean_norm': mean_norm,
                'std_norm': std_norm,
                'episode': self.current_episode
            })
            
            # Keep only recent history
            max_history = max(self._warmup_cfg.obs_norm_stability_window, 20)
            if len(self._obs_norm_history) > max_history:
                self._obs_norm_history.pop(0)
    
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

