"""
Fine-tune DEX on SurRoL tasks (NeedlePick, PegTransfer, GauzeRetrieve) with MetaWorld pretrained weights.

This script:
1. Loads MetaWorld pretrained DEX weights
2. Fine-tunes on SurRoL tasks (NeedlePick-v0, PegTransfer-v0, GauzeRetrieve-v0)
3. Uses the same DEX agent architecture
4. Saves outputs to output_logs/<Task>/meta_dex/seed{seed}/

Usage (from project root `DEX/DEX`):
    # NeedlePick
    python -m mw_rl.train_needle_dex task=NeedlePick-v0 seed=1
    
    # PegTransfer
    python -m mw_rl.train_needle_dex task=PegTransfer-v0 seed=1
    
    # GauzeRetrieve
    python -m mw_rl.train_needle_dex task=GauzeRetrieve-v0 seed=1
"""

from pathlib import Path
import sys
import glob
from typing import Optional

import hydra
from omegaconf import OmegaConf
import torch

# Ensure local package imports work when run as a script
THIS_DIR = Path(__file__).parent.resolve()
PROJECT_ROOT = THIS_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Register SurRoL environments BEFORE other imports
# This must happen before gym.make() is called
try:
    # Add SurRoL to path if it exists locally
    surrol_path = PROJECT_ROOT / "SurRoL"
    if surrol_path.exists():
        sys.path.insert(0, str(surrol_path))
        # Also add surrol package directory
        surrol_pkg_path = surrol_path / "surrol"
        if surrol_pkg_path.exists():
            sys.path.insert(0, str(surrol_path))
    
    import surrol.gym  # This registers all SurRoL environments
    print("✓ SurRoL environments registered")
except (ImportError, ModuleNotFoundError) as e:
    # SurRoL not available
    print(f"⚠ SurRoL not available ({e}). NeedlePick-v0 requires SurRoL.")
    print("Please ensure SurRoL is installed and accessible.")
    raise

from dex.trainers.rl_trainer import RLTrainer


def find_latest_mw_checkpoint(benchmark: str = "MT10", seed: int = 1) -> Optional[Path]:
    """Find the latest MetaWorld pretrained checkpoint."""
    ckpt_dir = PROJECT_ROOT / "checkpoints" / "metaworld" / benchmark
    if not ckpt_dir.exists():
        return None
    
    # Look for checkpoints matching pattern: dex_metaworld_pretrain_seed{seed}_*.pth
    pattern = str(ckpt_dir / f"dex_metaworld_pretrain_seed{seed}_*.pth")
    checkpoints = glob.glob(pattern)
    
    if not checkpoints:
        return None
    
    # Return the most recent one (by modification time)
    return Path(max(checkpoints, key=lambda p: Path(p).stat().st_mtime))


def load_pretrained_weights(agent, checkpoint_path: Path, device: str = "cpu"):
    """Load pretrained weights into agent."""
    if not checkpoint_path.exists():
        print(f"Warning: Checkpoint not found: {checkpoint_path}")
        return False
    
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        
        # Handle different checkpoint formats
        if "agent_state_dict" in checkpoint:
            state_dict = checkpoint["agent_state_dict"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint
        
        # Load agent weights (non-strict to handle dimension mismatches)
        missing_keys, unexpected_keys = agent.load_state_dict(state_dict, strict=False)
        
        if missing_keys:
            print(f"Note: Some keys not found in checkpoint (this is OK if env dims differ): {len(missing_keys)} keys")
        if unexpected_keys:
            print(f"Note: Some unexpected keys in checkpoint: {len(unexpected_keys)} keys")
        
        # Load normalizers if available
        if "o_norm" in checkpoint and hasattr(agent, "o_norm"):
            agent.o_norm = checkpoint["o_norm"]
        if "g_norm" in checkpoint and hasattr(agent, "g_norm"):
            agent.g_norm = checkpoint["g_norm"]
        
        print(f"✓ Loaded pretrained weights from: {checkpoint_path}")
        return True
        
    except Exception as e:
        print(f"Error loading checkpoint: {e}")
        return False


@hydra.main(version_base=None, config_path="../dex/configs", config_name="train")
def main(cfg):
    # Make config mutable
    OmegaConf.set_struct(cfg, False)
    
    # Ensure DEX agent
    if not hasattr(cfg, "agent") or cfg.agent.name != "DEX":
        agent_cfg_path = PROJECT_ROOT / "dex" / "configs" / "agent" / "dex.yaml"
        if agent_cfg_path.exists():
            agent_cfg = OmegaConf.load(agent_cfg_path)
            cfg.agent = agent_cfg
            print("✓ Loaded agent=dex config")
        else:
            if not hasattr(cfg, "agent"):
                cfg.agent = OmegaConf.create()
            cfg.agent.name = "DEX"
            print("⚠ Using existing cfg.agent with name='DEX' (dex.yaml not found)")
    
    # Set task (default to NeedlePick if not specified)
    if "task" not in cfg or cfg.task is None:
        cfg.task = "NeedlePick-v0"  # Default, but can be overridden for other tasks
    
    # Enable demonstrations for better early learning (increased for better early performance)
    if "num_demo" not in cfg or cfg.num_demo == 0:
        cfg.num_demo = 300  # Increased from 100 to 150 for stronger early guidance
    
    # Fine-tuning optimizations: Lower learning rates to preserve pretrained knowledge
    if hasattr(cfg, "agent"):
        OmegaConf.set_struct(cfg.agent, False)
        # Lower learning rates for fine-tuning (preserve pretrained weights better)
        cfg.agent.actor_lr = 3e-4  # Reduced further for stability
        cfg.agent.critic_lr = 5e-4  # Reduced further for stability
        # Increase update frequency for faster adaptation
        cfg.agent.update_epoch = 60  # Increased from 50
        print("✓ Applied fine-tuning optimizations:")
        print(f"  - Actor LR: {cfg.agent.actor_lr}")
        print(f"  - Critic LR: {cfg.agent.critic_lr}")
        print(f"  - Update Epoch: {cfg.agent.update_epoch}")
        print(f"  - Demonstrations: {cfg.num_demo}")
    
    # Pretrained weights configuration
    if "pretrained" not in cfg:
        cfg.pretrained = OmegaConf.create()
    if "mw_benchmark" not in cfg.pretrained:
        cfg.pretrained.mw_benchmark = "MT10"
    if "enabled" not in cfg.pretrained:
        cfg.pretrained.enabled = True
    if "checkpoint_path" not in cfg.pretrained:
        cfg.pretrained.checkpoint_path = None  # Auto-detect if None
    
    # Training steps: 3000 episodes × 50 steps = 150,000 steps
    default_steps = 100_001
    if "n_train_steps" not in cfg or cfg.n_train_steps == default_steps:
        max_timesteps = 50  # DEX standard episode length
        n_episodes = 3000
        cfg.n_train_steps = n_episodes * max_timesteps
    
    # Device auto-detection
    if "cuda" in cfg.device.lower() and not torch.cuda.is_available():
        print(f"CUDA not available. Switching from {cfg.device} to cpu.")
        cfg.device = "cpu"
    
    # Logging postfix (updated to reflect improvements)
    if getattr(cfg, "postfix", None) is None:
        cfg.postfix = "needle_mw_pretrained_improved"
    elif "improved" not in str(cfg.postfix):
        cfg.postfix = f"{cfg.postfix}_improved"
    
    # Disable WandB by default
    if not any("use_wb=True" in arg for arg in sys.argv):
        cfg.use_wb = False
    
    print("=" * 70)
    print(f"{cfg.task} Fine-tuning with MetaWorld Pretrained DEX")
    print("=" * 70)
    print(f"Task: {cfg.task}")
    print(f"Seed: {cfg.seed}")
    print(f"Training Steps: {cfg.n_train_steps}")
    print(f"Device: {cfg.device}")
    print(f"Agent: {cfg.agent.name}")
    print(f"Pretrained: {cfg.pretrained.enabled}")
    if cfg.pretrained.enabled:
        print(f"MetaWorld Benchmark: {cfg.pretrained.mw_benchmark}")
        print(f"Demonstrations: {cfg.num_demo}")
    if hasattr(cfg, "agent"):
        print(f"Actor LR: {cfg.agent.actor_lr} (with warmup: 1e-4 → {cfg.agent.actor_lr})")
        print(f"Critic LR: {cfg.agent.critic_lr} (with warmup: 1e-4 → {cfg.agent.critic_lr})")
        print(f"Update Epoch: {cfg.agent.update_epoch}")
        print(f"Warmup Episodes: 300")
    print("=" * 70)
    
    # Custom trainer with weight loading and custom output directory
    class NeedleFineTuneTrainer(RLTrainer):
        def _setup_logger(self):
            """Override logger setup to save to output_logs/NeedlePick/meta_dex/"""
            from dex.utils.mpi import update_mpi_config
            from dex.components.logger import Logger, WandBLogger, logger
            from pathlib import Path
            import os
            
            update_mpi_config(self.cfg)
            
            if self.is_chef:
                # Experiment name
                exp_name = f"{self.cfg.task}_meta_dex_demo{self.cfg.num_demo}_seed{self.cfg.seed}"
                if self.cfg.postfix is not None:
                    exp_name = exp_name + '_' + str(self.cfg.postfix)
                
                # Task mapping (same as base RLTrainer)
                task_mapping = {
                    'NeedlePick-v0': 'NeedlePick',
                    'PegTransfer-v0': 'PegTransfer',
                    'GauzeRetrieve-v0': 'Gauzeretrieve'
                }
                
                # Get base directory (same logic as base RLTrainer)
                if hasattr(self.cfg, 'cwd') and self.cfg.cwd:
                    cwd_path = Path(self.cfg.cwd).resolve()
                    base_dir = cwd_path
                    # Navigate up until we find output_logs
                    max_levels = 10
                    for _ in range(max_levels):
                        if (base_dir / 'output_logs').exists():
                            break
                        if base_dir.parent == base_dir:
                            break
                        base_dir = base_dir.parent
                    # If output_logs not found, navigate up from exp_local
                    if not (base_dir / 'output_logs').exists():
                        temp = cwd_path
                        while 'exp_local' in str(temp) and temp.parent != temp:
                            temp = temp.parent
                        base_dir = temp
                else:
                    base_dir = Path.cwd()
                
                # Map task to folder name
                task_folder = task_mapping.get(self.cfg.task, self.cfg.task.replace('-v0', ''))
                
                # Use 'meta_dex' as agent folder
                agent_folder = 'meta_dex'
                
                # Create output_logs path: output_logs/NeedlePick/meta_dex/seed{seed}/
                output_logs_dir = base_dir / 'output_logs' / task_folder / agent_folder / f'seed{self.cfg.seed}'
                output_logs_dir.mkdir(parents=True, exist_ok=True)
                
                # Override work_dir
                self.work_dir = output_logs_dir
                
                if self.cfg.use_wb:
                    self.wb = WandBLogger(
                        exp_name=exp_name,
                        project_name=self.cfg.project_name,
                        entity=self.cfg.entity_name,
                        path=self.work_dir,
                        conf=self.cfg
                    )
                self.logger = Logger(self.work_dir)
                self.termlog = logger
                self.termlog.info(f'Output directory: {self.work_dir}')
            else:
                self.wb, self.logger, self.termlog = None, None, None
        
        def _setup_misc(self):
            """Ensure demonstrations load from project root and trainer state is initialized."""
            from dex.utils.rl_utils import init_buffer
            from dex.utils.general_utils import Timer, set_seed_everywhere
            import os

            old_cwd = os.getcwd()
            try:
                # Hydra changes cwd; switch to project root so SurRoL demos resolve
                os.chdir(PROJECT_ROOT)
                if getattr(self.cfg, "num_demo", 0) > 0:
                    init_buffer(self.cfg, self.buffer, self.agent, normalize=False)
                    init_buffer(self.cfg, self.demo_buffer, self.agent, normalize=True)
            finally:
                os.chdir(old_cwd)

            if self.is_chef:
                self.model_dir = self.work_dir / 'model'
                self.model_dir.mkdir(parents=True, exist_ok=True)
                for file in self.model_dir.iterdir():
                    file.unlink()

            self.device = torch.device(self.cfg.device)
            self.timer = Timer()
            self._global_step = 0
            self._global_episode = 0
            set_seed_everywhere(self.cfg.seed)

        def _setup_agent(self):
            """Setup agent and load pretrained weights if enabled."""
            from dex.agents.factory import make_agent
            
            self.agent = make_agent(self.env_params, self.buffer_sampler, self.cfg.agent)
            
            # Store original learning rates for warmup
            self.original_actor_lr = self.cfg.agent.actor_lr
            self.original_critic_lr = self.cfg.agent.critic_lr
            self.warmup_episodes = 300  # Faster adaptation while still gentle
            self._current_episode = 0
            
            # Load pretrained weights if enabled
            if cfg.pretrained.enabled:
                checkpoint_path = cfg.pretrained.checkpoint_path
                
                # Auto-detect if not specified
                if checkpoint_path is None:
                    checkpoint_path = find_latest_mw_checkpoint(
                        benchmark=cfg.pretrained.mw_benchmark,
                        seed=cfg.seed
                    )
                
                if checkpoint_path:
                    success = load_pretrained_weights(
                        agent=self.agent,
                        checkpoint_path=checkpoint_path,
                        device=cfg.device
                    )
                    if not success:
                        print("Warning: Failed to load pretrained weights. Starting from scratch.")
                else:
                    print(f"Warning: No pretrained checkpoint found for {cfg.pretrained.mw_benchmark} seed={cfg.seed}")
                    print("Starting training from scratch.")
            
            # Initialize learning rate warmup (start at 1e-4, ramp to target over 300 episodes)
            self._apply_lr_warmup(episode=0)
        
        def _apply_lr_warmup(self, episode: int):
            """Apply learning rate warmup: start low, ramp to target over warmup_episodes."""
            if episode < self.warmup_episodes:
                # Linear warmup: start at 1e-4, ramp to target
                warmup_start_lr = 1e-4  # Slightly faster start for adaptation
                progress = episode / self.warmup_episodes
                
                current_actor_lr = warmup_start_lr + (self.original_actor_lr - warmup_start_lr) * progress
                current_critic_lr = warmup_start_lr + (self.original_critic_lr - warmup_start_lr) * progress
            else:
                # After warmup, use target learning rates
                current_actor_lr = self.original_actor_lr
                current_critic_lr = self.original_critic_lr
            
            # Apply learning rates to optimizers
            for param_group in self.agent.actor_optimizer.param_groups:
                param_group['lr'] = current_actor_lr
            for param_group in self.agent.critic_optimizer.param_groups:
                param_group['lr'] = current_critic_lr
            
            # Log LR changes at key milestones
            if episode == 0:
                warmup_start_lr = 1e-4
                print(f"✓ Learning rate warmup initialized:")
                print(f"  - Starting LR: {warmup_start_lr} (both actor & critic)")
                print(f"  - Target Actor LR: {self.original_actor_lr}")
                print(f"  - Target Critic LR: {self.original_critic_lr}")
                print(f"  - Warmup episodes: {self.warmup_episodes}")
            elif episode == self.warmup_episodes:
                print(f"✓ Learning rate warmup complete (episode {episode})")
                print(f"  - Actor LR: {current_actor_lr}")
                print(f"  - Critic LR: {current_critic_lr}")
        
        def _train_episode(self, log_every_episodes, seed_until_steps):
            """Override _train_episode to apply learning rate warmup."""
            # Update learning rate based on current episode (before training)
            if hasattr(self, '_global_episode'):
                episode = self._global_episode
                if episode <= self.warmup_episodes:
                    self._apply_lr_warmup(episode)
            
            # Call parent _train_episode
            super()._train_episode(log_every_episodes, seed_until_steps)
    
    exp = NeedleFineTuneTrainer(cfg)
    exp.train()


if __name__ == "__main__":
    main()

