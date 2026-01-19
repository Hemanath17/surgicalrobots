"""
SurRoL Multi-Task Pre-Training Script

Pre-trains DEX-BlackDROPS-WhiteBox agent on multiple SurRoL tasks for transfer learning.
This is a Python 3.8 compatible alternative to Meta-World pre-training.

Usage:
    python pretrain_surrol.py seed=1 tasks=NeedlePick-v0,PegTransfer-v0,GauzeRetrieve-v0
"""

import hydra
from omegaconf import OmegaConf
import os
import torch
from pathlib import Path
import sys
import gym
import numpy as np
from typing import List

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from dex.trainers.rl_trainer import RLTrainer
from dex.utils.rl_utils import get_env_params
from metaworld_integration.utils.weight_transfer import save_pretrained_weights


class MultiTaskSurRoLTrainer(RLTrainer):
    """
    Multi-task trainer that cycles through multiple SurRoL tasks for pre-training.
    """
    
    def __init__(self, cfg, task_list: List[str]):
        self.task_list = task_list
        self.current_task_idx = 0
        self.episodes_per_task = cfg.get('episodes_per_task', 333)  # Distribute episodes across tasks
        self.task_episode_counts = {task: 0 for task in task_list}
        super().__init__(cfg)
    
    def _setup_env(self):
        """Set up environment for the first task."""
        # Start with first task
        self.cfg.task = self.task_list[0]
        self.train_env = gym.make(self.task_list[0])
        self.eval_env = gym.make(self.task_list[0])
        self.env_params = get_env_params(self.train_env, self.cfg)
        print(f"Initialized with task: {self.task_list[0]}")
    
    def _switch_task(self):
        """Switch to next task in the list."""
        self.current_task_idx = (self.current_task_idx + 1) % len(self.task_list)
        new_task = self.task_list[self.current_task_idx]
        
        # Close old environments
        self.train_env.close()
        self.eval_env.close()
        
        # Create new environments
        self.cfg.task = new_task
        self.train_env = gym.make(new_task)
        self.eval_env = gym.make(new_task)
        self.env_params = get_env_params(self.train_env, self.cfg)
        
        # Update agent task name for WhiteBox
        OmegaConf.set_struct(self.cfg.agent, False)
        self.cfg.agent.task_name = new_task
        
        print(f"Switched to task: {new_task} (Episode {self.global_episode})")
    
    def train(self):
        """Override train to handle task switching."""
        n_train_episodes = int(self.cfg.n_train_steps / self.env_params['max_timesteps'])
        n_eval_episodes = int(n_train_episodes / self.cfg.n_eval) * self.cfg.mpi.num_workers
        n_save_episodes = int(n_train_episodes / self.cfg.n_save) * self.cfg.mpi.num_workers
        n_log_episodes = int(n_train_episodes / self.cfg.n_log) * self.cfg.mpi.num_workers

        assert n_save_episodes > n_eval_episodes
        if n_save_episodes % n_eval_episodes != 0:
            n_save_episodes = int(n_save_episodes / n_eval_episodes) * n_eval_episodes

        from dex.utils.general_utils import Every, Until
        train_until_episode = Until(n_train_episodes)
        save_every_episodes = Every(n_save_episodes)
        eval_every_episodes = Every(n_eval_episodes)
        log_every_episodes = Every(n_log_episodes)
        from dex.utils.general_utils import Until as UntilUtil
        seed_until_steps = UntilUtil(self.cfg.n_seed_steps)

        if self.is_chef:
            self.termlog.info(f'Starting multi-task pre-training on {len(self.task_list)} tasks')
            self.termlog.info(f'Tasks: {", ".join(self.task_list)}')
        
        last_task_switch_episode = 0
        while train_until_episode(self.global_episode):
            # Switch task every N episodes
            if (self.global_episode - last_task_switch_episode) >= self.episodes_per_task:
                self._switch_task()
                last_task_switch_episode = self.global_episode
                self.task_episode_counts[self.cfg.task] += self.episodes_per_task
            
            self._train_episode(log_every_episodes, seed_until_steps)

            if eval_every_episodes(self.global_episode):
                score = self.eval()
                if hasattr(self.agent, 'update_eval_success_rate'):
                    self.agent.update_eval_success_rate(score)

            if not self.cfg.dont_save and save_every_episodes(self.global_episode) and self.is_chef:
                from dex.components.checkpointer import CheckpointHandler
                filename = CheckpointHandler.get_ckpt_name(self.global_episode)
                CheckpointHandler.save_checkpoint({
                    'episode': self.global_episode,
                    'global_step': self.global_step,
                    'state_dict': self.agent.state_dict(),
                    'o_norm': self.agent.o_norm,
                    'g_norm': self.agent.g_norm,
                    'score': score,
                }, self.model_dir, filename)
                self.termlog.info(f'Save checkpoint to {os.path.join(self.model_dir, filename)}')
        
        # Save final pre-trained weights
        if self.is_chef:
            checkpoint_dir = Path("checkpoints") / "surrol_pretrain" / "multi_task"
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            
            final_episode = self.global_episode
            final_score = getattr(self, '_last_eval_score', 0.0)
            
            checkpoint_path = save_pretrained_weights(
                agent=self.agent,
                save_dir=str(checkpoint_dir.parent),
                benchmark="multi_task",
                seed=self.cfg.seed,
                episode=final_episode,
                score=final_score
            )
            
            print("=" * 70)
            print(f"Multi-task pre-training complete!")
            print(f"Tasks trained: {', '.join(self.task_list)}")
            print(f"Episodes per task: {dict(self.task_episode_counts)}")
            print(f"Final checkpoint: {checkpoint_path}")
            print(f"Final score: {final_score:.2%}")
            print("=" * 70)
    
    def eval(self):
        """Override eval to store score."""
        score = super().eval()
        self._last_eval_score = score
        return score


@hydra.main(version_base=None, config_path="dex/configs", config_name="train")
def main(cfg):
    # Get task list from config or command line
    OmegaConf.set_struct(cfg, False)
    tasks_str = OmegaConf.select(cfg, 'tasks', default='NeedlePick-v0,PegTransfer-v0,GauzeRetrieve-v0')
    task_list = [t.strip() for t in tasks_str.split(',')]
    
    # Load agent config
    if not hasattr(cfg, 'agent') or cfg.agent.name != 'DEX-BlackDROPS-WhiteBox':
        script_dir = Path(__file__).parent
        agent_config_path = script_dir / "dex" / "configs" / "agent" / "dex_blackdrops_whitebox.yaml"
        if agent_config_path.exists():
            agent_cfg = OmegaConf.load(agent_config_path)
            cfg.agent = agent_cfg
            print("✓ Loaded agent=dex_blackdrops_whitebox config")
    
    # Set initial task
    cfg.task = task_list[0]
    cfg.agent.task_name = task_list[0]
    
    # Override training steps for pre-training (1000 episodes total, distributed across tasks)
    if 'n_train_steps' not in cfg or cfg.n_train_steps == 100_001:
        max_timesteps = 150  # SurRoL default
        n_episodes = 1000
        cfg.n_train_steps = n_episodes * max_timesteps
        cfg.episodes_per_task = n_episodes // len(task_list)  # Distribute evenly
    
    # Set postfix
    if cfg.postfix is None:
        cfg.postfix = "surrol_pretrain"
    
    # Disable WandB by default
    if not any('use_wb=True' in arg for arg in sys.argv):
        cfg.use_wb = False
    
    # Auto-detect device
    if 'cuda' in cfg.device.lower() and not torch.cuda.is_available():
        print(f"CUDA not available. Switching from {cfg.device} to CPU.")
        cfg.device = 'cpu'
    
    print("=" * 70)
    print("SurRoL Multi-Task Pre-Training")
    print("=" * 70)
    print(f"Tasks: {', '.join(task_list)}")
    print(f"Seed: {cfg.seed}")
    print(f"Training Steps: {cfg.n_train_steps}")
    print(f"Episodes per task: {cfg.episodes_per_task}")
    print(f"Device: {cfg.device}")
    print(f"Agent: {cfg.agent.name}")
    print("=" * 70)
    
    # Run training
    exp = MultiTaskSurRoLTrainer(cfg, task_list)
    exp.train()


if __name__ == "__main__":
    main()

