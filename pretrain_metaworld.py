"""
Meta-World Pre-Training Script

Pre-trains DEX-BlackDROPS-WhiteBox agent on Meta-World tasks (MT10) for 1000 episodes.
The pre-trained weights are then reused for all SurRoL fine-tuning tasks.

Usage:
    python pretrain_metaworld.py seed=1 benchmark=MT10
    python pretrain_metaworld.py seed=1 benchmark=MT10 n_train_steps=150000
"""

import hydra
from omegaconf import OmegaConf
import os
import torch
from pathlib import Path
import sys

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from dex.trainers.rl_trainer import RLTrainer
from metaworld_integration.adapters.metaworld_adapter import create_metaworld_env
from metaworld_integration.utils.weight_transfer import save_pretrained_weights
from dex.utils.rl_utils import get_env_params
import gym


@hydra.main(version_base=None, config_path="dex/configs", config_name="train")
def main(cfg):
    # Get benchmark from config or command line override
    # Use OmegaConf.select to safely get benchmark, allowing it to be added via +benchmark=MT10
    OmegaConf.set_struct(cfg, False)  # Allow adding new keys
    benchmark = OmegaConf.select(cfg, 'benchmark', default='MT10')
    if 'benchmark' not in cfg:
        cfg.benchmark = benchmark
    
    # Override task to Meta-World
    task_name = f"MetaWorld-{benchmark}"
    cfg.task = task_name
    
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
    
    # Set task name in agent config (for auto WhiteBox disable)
    OmegaConf.set_struct(cfg.agent, False)
    cfg.agent.task_name = task_name
    
    # Meta-World doesn't need demonstrations - set to 0
    cfg.num_demo = 0
    
    # Override training steps for pre-training (1000 episodes)
    # Assuming ~150 steps per episode on average
    if 'n_train_steps' not in cfg or cfg.n_train_steps == 100_001:
        max_timesteps = 500  # Meta-World default
        n_episodes = 1000
        cfg.n_train_steps = n_episodes * max_timesteps
    
    # Set postfix for separate logging
    if cfg.postfix is None:
        cfg.postfix = "metaworld_pretrain"
    elif "metaworld" not in str(cfg.postfix):
        cfg.postfix = f"{cfg.postfix}_metaworld_pretrain"
    
    # Disable WandB by default for pre-training
    if not any('use_wb=True' in arg for arg in sys.argv):
        cfg.use_wb = False
    
    # Auto-detect device
    if 'cuda' in cfg.device.lower() and not torch.cuda.is_available():
        print(f"CUDA not available. Switching from {cfg.device} to CPU.")
        cfg.device = 'cpu'
    
    print("=" * 70)
    print("Meta-World Pre-Training")
    print("=" * 70)
    print(f"Benchmark: {benchmark}")
    print(f"Task: {task_name}")
    print(f"Seed: {cfg.seed}")
    print(f"Training Steps: {cfg.n_train_steps}")
    print(f"Device: {cfg.device}")
    print(f"Agent: {cfg.agent.name}")
    print("=" * 70)
    
    # Create custom environment setup for Meta-World
    class MetaWorldTrainer(RLTrainer):
        def __init__(self, cfg):
            # Store config for later use
            self._metaworld_cfg = cfg
            super().__init__(cfg)
        def _setup_env(self):
            """Override to use Meta-World adapter."""
            try:
                # Get benchmark from config
                bench = OmegaConf.select(self.cfg, 'benchmark', default='MT10')
                metaworld_env = create_metaworld_env(bench, seed=self.cfg.seed)
                self.train_env = metaworld_env
                self.eval_env = create_metaworld_env(bench, seed=self.cfg.seed + 1000)  # Different seed for eval
                self.env_params = get_env_params(self.train_env, self.cfg)
            except ImportError as e:
                print(f"Error: Meta-World not installed. Install with: pip install metaworld")
                raise
            except Exception as e:
                print(f"Error creating Meta-World environment: {e}")
                raise
        
        def _setup_misc(self):
            """Override to skip demo loading for Meta-World (no demos needed)."""
            from dex.utils.rl_utils import init_buffer
            # Skip demo loading for Meta-World (num_demo=0)
            # Only initialize normalizers with empty buffer
            if self.cfg.num_demo > 0:
                init_buffer(self.cfg, self.buffer, self.agent, normalize=False)
                init_buffer(self.cfg, self.demo_buffer, self.agent, normalize=True)
            else:
                # For Meta-World, just initialize normalizers without demos
                # The normalizers will be updated during training
                # Store a dummy episode in demo_buffer to prevent sampling errors
                # We'll override the update method to skip demo sampling when buffer is empty
                pass
            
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
            """Override to create agent with no-demo support."""
            from dex.agents.factory import make_agent
            self.agent = make_agent(self.env_params, self.buffer_sampler, self.cfg.agent)
            
            # Patch agent's update method to handle empty demo_buffer
            if self.cfg.num_demo == 0:
                original_update = self.agent.update
                def update_with_no_demo(replay_buffer, demo_buffer):
                    # Check if demo_buffer is empty
                    if hasattr(demo_buffer, 'current_size') and demo_buffer.current_size == 0:
                        # Use replay_buffer for both (no demo guidance)
                        return original_update(replay_buffer, replay_buffer)
                    else:
                        return original_update(replay_buffer, demo_buffer)
                self.agent.update = update_with_no_demo
        
        def train(self):
            """Override train to save pre-trained weights with standardized naming."""
            # Call parent train
            super().train()
            
            # Save final pre-trained weights with standardized naming
            if self.is_chef:
                bench = OmegaConf.select(self.cfg, 'benchmark', default='MT10')
                checkpoint_dir = Path("checkpoints") / "metaworld" / bench
                checkpoint_dir.mkdir(parents=True, exist_ok=True)
                
                # Get final episode and score
                final_episode = self.global_episode
                final_score = getattr(self, '_last_eval_score', 0.0)
                
                # Save with standardized naming
                checkpoint_path = save_pretrained_weights(
                    agent=self.agent,
                    save_dir=str(checkpoint_dir.parent),
                    benchmark=bench,
                    seed=self.cfg.seed,
                    episode=final_episode,
                    score=final_score
                )
                
                print("=" * 70)
                print(f"Pre-training complete!")
                print(f"Final checkpoint saved to: {checkpoint_path}")
                print(f"Final episode: {final_episode}")
                print(f"Final score: {final_score:.2%}")
                print("=" * 70)
        
        def eval(self):
            """Override eval to store score."""
            score = super().eval()
            self._last_eval_score = score
            return score
    
    # Run training
    exp = MetaWorldTrainer(cfg)
    exp.train()


if __name__ == "__main__":
    main()

