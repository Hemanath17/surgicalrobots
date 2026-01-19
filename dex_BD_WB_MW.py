"""
DEX-BlackDROPS-WhiteBox-MetaWorld Unified Training Pipeline

Main training script that handles:
1. Automatic Meta-World pre-training (if enabled and weights don't exist)
2. SurRoL fine-tuning with pre-trained weights
3. Automatic task detection and WhiteBox management
4. Unified pipeline for complete training workflow

Usage:
    # Full pipeline (auto pre-train + fine-tune)
    python dex_BD_WB_MW.py task=NeedlePick-v0 agent=dex_blackdrops_whitebox metaworld.enabled=true metaworld.auto_pretrain=true
    
    # Fine-tune only (with existing pre-trained weights)
    python dex_BD_WB_MW.py task=NeedlePick-v0 agent=dex_blackdrops_whitebox metaworld.enabled=true metaworld.auto_pretrain=false
    
    # SurRoL only (no Meta-World, existing behavior)
    python dex_BD_WB_MW.py task=NeedlePick-v0 agent=dex_blackdrops_whitebox metaworld.enabled=false
"""

import hydra
from omegaconf import OmegaConf, DictConfig
import os
import torch
from pathlib import Path
import sys
import subprocess

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

# Register SurRoL environments BEFORE other imports
# This must happen before gym.make() is called
try:
    # Add SurRoL to path if it exists locally
    surrol_path = Path(__file__).parent / "SurRoL"
    if surrol_path.exists():
        sys.path.insert(0, str(surrol_path))
        # Also add surrol package directory
        surrol_pkg_path = surrol_path / "surrol"
        if surrol_pkg_path.exists():
            sys.path.insert(0, str(surrol_path))
    
    import surrol.gym  # This registers all SurRoL environments
    print("✓ SurRoL environments registered")
except (ImportError, ModuleNotFoundError) as e:
    # SurRoL not available, will use Meta-World environments
    print(f"⚠ SurRoL not available ({e}), using Meta-World environments only")
    pass

from dex.trainers.rl_trainer import RLTrainer
from metaworld_integration.utils.task_detector import is_metaworld_task, is_surrol_task
from metaworld_integration.utils.weight_transfer import (
    find_latest_pretrained_weights,
    transfer_weights
)
import glob
from dex.utils.rl_utils import get_env_params
import gym


def check_and_pretrain(cfg: DictConfig) -> bool:
    """
    Check if pre-trained weights exist, and run pre-training if needed.
    Supports both Meta-World and SurRoL multi-task pre-training.
    
    Args:
        cfg: Configuration object
    
    Returns:
        True if pre-training was successful or weights exist, False otherwise
    """
    metaworld_cfg = cfg.get('metaworld', {})
    pretrain_cfg = cfg.get('pretrain', {})
    
    # Determine pre-training approach - prioritize Meta-World if enabled
    use_metaworld = metaworld_cfg.get('enabled', False)
    use_surrol = pretrain_cfg.get('enabled', True) and not use_metaworld  # Only use SurRoL if Meta-World is disabled
    
    if not use_metaworld and not use_surrol:
        return True  # Pre-training disabled
    
    # Check auto_pretrain flag - respect Meta-World setting
    if use_metaworld:
        auto_pretrain = metaworld_cfg.get('auto_pretrain', True)
    else:
        auto_pretrain = pretrain_cfg.get('auto_pretrain', True)
    
    if not auto_pretrain:
        return True  # Auto pre-training disabled
    
    seed = cfg.seed
    
    # Check for Meta-World pre-trained weights first (if enabled)
    if use_metaworld:
        benchmark = metaworld_cfg.get('benchmark', 'MT10')
        base_dir = metaworld_cfg.get('checkpoint_dir', 'checkpoints/metaworld')
        
        checkpoint_path = find_latest_pretrained_weights(
            base_dir=base_dir,
            benchmark=benchmark,
            seed=seed
        )
        
        if checkpoint_path is not None:
            print(f"✓ Pre-trained weights found: {checkpoint_path}")
            return True
        
        print("=" * 70)
        print("Pre-trained weights not found. Starting Meta-World pre-training...")
        print("=" * 70)
        
        pretrain_script = Path(__file__).parent / "pretrain_metaworld.py"
        if not pretrain_script.exists():
            print(f"Error: Pre-training script not found: {pretrain_script}")
            return False
        
        cmd = [
            sys.executable,
            str(pretrain_script),
            f"seed={seed}",
            f"+benchmark={benchmark}",
        ]
        
        if 'n_train_steps' in metaworld_cfg:
            cmd.append(f"n_train_steps={metaworld_cfg.n_train_steps}")
        
        print(f"Running: {' '.join(cmd)}")
        
        try:
            result = subprocess.run(cmd, check=True, capture_output=False)
            print("✓ Meta-World pre-training completed successfully")
            return True
        except subprocess.CalledProcessError as e:
            print(f"Error: Pre-training failed with exit code {e.returncode}")
            return False
        except Exception as e:
            print(f"Error running pre-training: {e}")
            return False
    
    # Fallback to SurRoL pre-training (if Meta-World is disabled)
    elif use_surrol:
        base_dir = pretrain_cfg.get('checkpoint_dir', 'checkpoints/surrol_pretrain')
        benchmark = pretrain_cfg.get('benchmark', 'multi_task')
        
        # Check if pre-trained weights exist
        checkpoint_path = find_latest_pretrained_weights(
            base_dir=base_dir,
            benchmark=benchmark,
            seed=seed
        )
        
        if checkpoint_path is not None:
            print(f"✓ Pre-trained weights found: {checkpoint_path}")
            return True
        
        # Run SurRoL multi-task pre-training
        print("=" * 70)
        print("Pre-trained weights not found. Starting SurRoL multi-task pre-training...")
        print("=" * 70)
        
        pretrain_script = Path(__file__).parent / "pretrain_surrol.py"
        if not pretrain_script.exists():
            print(f"Error: Pre-training script not found: {pretrain_script}")
            return False
        
        # Get task list
        tasks = pretrain_cfg.get('tasks', 'NeedlePick-v0,PegTransfer-v0,GauzeRetrieve-v0')
        
        cmd = [
            sys.executable,
            str(pretrain_script),
            f"seed={seed}",
            f"+tasks={tasks}",
        ]
        
        if 'n_train_steps' in pretrain_cfg:
            cmd.append(f"n_train_steps={pretrain_cfg.n_train_steps}")
        
        print(f"Running: {' '.join(cmd)}")
        
        try:
            result = subprocess.run(cmd, check=True, capture_output=False)
            print("✓ SurRoL pre-training completed successfully")
            return True
        except subprocess.CalledProcessError as e:
            print(f"Error: Pre-training failed with exit code {e.returncode}")
            return False
        except Exception as e:
            print(f"Error running pre-training: {e}")
            return False
    
    return True


@hydra.main(version_base=None, config_path="dex/configs", config_name="train")
def main(cfg):
    # Load agent config (DEX-BlackDROPS-WhiteBox)
    if not hasattr(cfg, 'agent') or cfg.agent.name != 'DEX-BlackDROPS-WhiteBox':
        script_dir = Path(__file__).parent
        agent_config_path = script_dir / "dex" / "configs" / "agent" / "dex_blackdrops_whitebox.yaml"
        if agent_config_path.exists():
            agent_cfg = OmegaConf.load(agent_config_path)
            cfg.agent = agent_cfg
            print("✓ Loaded agent=dex_blackdrops_whitebox config")
        else:
            raise FileNotFoundError(f"Config file not found: {agent_config_path}")
    
    # Set task name in agent config
    OmegaConf.set_struct(cfg.agent, False)
    cfg.agent.task_name = cfg.task
    
    # Check pre-training configuration
    pretrain_cfg = cfg.get('pretrain', OmegaConf.create({'enabled': True, 'auto_pretrain': True}))
    metaworld_cfg = cfg.get('metaworld', OmegaConf.create({'enabled': False}))
    
    # Auto pre-train if enabled (defaults to SurRoL multi-task, Python 3.8 compatible)
    if pretrain_cfg.get('enabled', True) and pretrain_cfg.get('auto_pretrain', True):
        if not check_and_pretrain(cfg):
            print("Warning: Pre-training failed or was skipped. Continuing with fine-tuning...")
    
    # Override training steps for fine-tuning (2000 episodes)
    # Get actual episode length from environment
    if is_surrol_task(cfg.task):
        # Create a temporary environment to get actual max_episode_steps
        temp_env = gym.make(cfg.task)
        actual_max_timesteps = temp_env._max_episode_steps
        temp_env.close()
        
        n_episodes = 2000  # Fixed 2000 episodes for fine-tuning
        cfg.n_train_steps = n_episodes * actual_max_timesteps
        print(f"Fine-tuning for {n_episodes} episodes ({cfg.n_train_steps} steps)")
        print(f"  Using actual episode length: {actual_max_timesteps} steps (not hardcoded 150)")
    
    # Auto-detect device
    if 'cuda' in cfg.device.lower() and not torch.cuda.is_available():
        print(f"CUDA not available. Switching from {cfg.device} to CPU.")
        cfg.device = 'cpu'
    
    # Set postfix for separate logging
    if cfg.postfix is None:
        cfg.postfix = "metaworld_finetune" if metaworld_cfg.get('enabled', False) else "whitebox"
    elif "metaworld" not in str(cfg.postfix) and metaworld_cfg.get('enabled', False):
        cfg.postfix = f"{cfg.postfix}_metaworld_finetune"
    
    # Disable WandB by default (can be overridden)
    if not any('use_wb=True' in arg for arg in sys.argv):
        cfg.use_wb = False
    
    print("=" * 70)
    print("DEX-BlackDROPS-WhiteBox-MetaWorld Training")
    print("=" * 70)
    print(f"Task: {cfg.task}")
    print(f"Seed: {cfg.seed}")
    print(f"Training Steps: {cfg.n_train_steps}")
    print(f"Device: {cfg.device}")
    print(f"Agent: {cfg.agent.name}")
    pretrain_cfg = cfg.get('pretrain', OmegaConf.create({'enabled': True}))
    print(f"Pre-training Enabled: {pretrain_cfg.get('enabled', True)}")
    if pretrain_cfg.get('enabled', True):
        print(f"Pre-training Type: SurRoL Multi-Task (Python 3.8 compatible)")
    print(f"Meta-World Enabled: {metaworld_cfg.get('enabled', False)}")
    if metaworld_cfg.get('enabled', False):
        print(f"Meta-World Benchmark: {metaworld_cfg.get('benchmark', 'MT10')}")
    print("=" * 70)
    
    # Create custom trainer with weight loading
    class MetaWorldFineTuneTrainer(RLTrainer):
        def _setup_misc(self):
            """Override to handle demo loading with correct path resolution."""
            from dex.utils.rl_utils import init_buffer
            import os
            from pathlib import Path
            
            # Get the script directory (where dex_BD_WB_MW.py is located)
            script_dir = Path(__file__).parent.resolve()
            
            # Try to load demos with correct path
            # The init_buffer function uses os.getcwd(), so we need to ensure we're in the right directory
            old_cwd = os.getcwd()
            try:
                # Change to script directory where SurRoL folder is located
                os.chdir(script_dir)
                init_buffer(self.cfg, self.buffer, self.agent, normalize=False)
                init_buffer(self.cfg, self.demo_buffer, self.agent, normalize=True)
            except FileNotFoundError as e:
                print(f"Warning: Demo file not found: {e}")
                print(f"  Continuing without demonstrations...")
                # Initialize normalizers will be done during training
            finally:
                # Restore original working directory
                os.chdir(old_cwd)
            
            if self.is_chef:
                self.model_dir = self.work_dir / 'model'
                self.model_dir.mkdir(parents=True, exist_ok=True)
                import os
                for file in os.listdir(self.model_dir):
                    os.remove(self.model_dir / file)

            self.device = torch.device(self.cfg.device)
            from dex.utils.general_utils import Timer
            self.timer = Timer()
            self._global_step = 0
            self._global_episode = 0
            from dex.utils.general_utils import set_seed_everywhere
            set_seed_everywhere(self.cfg.seed)
        
        def _setup_agent(self):
            """Override to load pre-trained weights if Meta-World is enabled."""
            super()._setup_agent()
            
            # Set task_name in agent for task-specific config access
            if hasattr(self.agent, 'task_name'):
                # Task name should already be set, but ensure it's accessible
                pass
            elif hasattr(self.cfg, 'task'):
                # Set task name from config
                task_name = str(self.cfg.task).lower()
                if hasattr(self.agent, '_agent_cfg'):
                    if not hasattr(self.agent._agent_cfg, 'task_name'):
                        self.agent._agent_cfg.task_name = task_name
                # Also set directly on agent if possible
                if hasattr(self.agent, 'task_name'):
                    self.agent.task_name = task_name
            
            # Load pre-trained weights if pre-training is enabled
            pretrain_cfg = OmegaConf.select(self.cfg, 'pretrain', default=OmegaConf.create({'enabled': True}))
            
            if pretrain_cfg.get('enabled', True):
                seed = self.cfg.seed
                checkpoint_path = None
                base_dir = None
                benchmark = None
                
                # Prioritize Meta-World weights if enabled
                if metaworld_cfg.get('enabled', False):
                    metaworld_base_dir = metaworld_cfg.get('checkpoint_dir', 'checkpoints/metaworld')
                    metaworld_benchmark = metaworld_cfg.get('benchmark', 'MT10')
                    checkpoint_path = find_latest_pretrained_weights(
                        base_dir=metaworld_base_dir,
                        benchmark=metaworld_benchmark,
                        seed=seed
                    )
                    if checkpoint_path:
                        base_dir = metaworld_base_dir
                        benchmark = metaworld_benchmark
                
                # Fallback to SurRoL weights if Meta-World not enabled or weights not found
                if not checkpoint_path:
                    surrol_base_dir = pretrain_cfg.get('checkpoint_dir', 'checkpoints/surrol_pretrain')
                    surrol_benchmark = pretrain_cfg.get('benchmark', 'multi_task')
                    checkpoint_path = pretrain_cfg.get('pretrained_weights', None)
                    if checkpoint_path == 'auto' or checkpoint_path is None:
                        checkpoint_path = find_latest_pretrained_weights(
                            base_dir=surrol_base_dir,
                            benchmark=surrol_benchmark,
                            seed=seed
                        )
                    if checkpoint_path:
                        base_dir = surrol_base_dir
                        benchmark = surrol_benchmark
                
                # Transfer weights
                if checkpoint_path:
                    success = transfer_weights(
                        agent=self.agent,
                        checkpoint_path=checkpoint_path,
                        base_dir=base_dir,
                        benchmark=benchmark,
                        seed=seed,
                        device=self.cfg.device,
                        strict=False  # Allow partial matching
                    )
                    if success:
                        print(f"✓ Loaded pre-trained weights for fine-tuning")
                        # Print warm-up info if Meta-World is enabled
                        if metaworld_cfg.get('enabled', False):
                            task_specific = self.cfg.agent.get('task_specific_hyperparameters', {})
                            task_name = str(self.cfg.task).lower()
                            task_key = None
                            if 'needle' in task_name and 'pick' in task_name:
                                task_key = 'needle_pick'
                            elif 'peg' in task_name and 'transfer' in task_name:
                                task_key = 'peg_transfer'
                            elif 'gauze' in task_name or 'tissue' in task_name:
                                task_key = 'gauze_retrieve'
                            
                            if task_key and task_key in task_specific:
                                mw_cfg = task_specific[task_key].get('metaworld_finetuning', {})
                                if mw_cfg.get('enabled', False):
                                    warmup_ep = mw_cfg.get('warmup_episodes', 0)
                                    freeze_layers = mw_cfg.get('freeze_early_layers', False)
                                    num_frozen = mw_cfg.get('num_frozen_layers', 0)
                                    print(f"  Meta-World fine-tuning: Warm-up={warmup_ep} episodes, Freeze layers={freeze_layers} ({num_frozen} layers)")
                    else:
                        print(f"Warning: Failed to load pre-trained weights. Starting from scratch.")
                else:
                    print(f"Warning: No pre-trained weights found. Starting from scratch.")
    
    # Run training
    exp = MetaWorldFineTuneTrainer(cfg)
    exp.train()


if __name__ == "__main__":
    main()
