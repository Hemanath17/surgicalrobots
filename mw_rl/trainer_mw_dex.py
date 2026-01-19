"""
Meta-World trainer for plain DEX (no BlackDROPS, no WhiteBox).

This plugs Meta-World environments (via MetaWorldAdapter) into the existing
DEX RLTrainer, while:
- Using the DEX agent (`agent.name: DEX`) - same base model as standard DEX
- Supporting num_demo = 0 (no demonstrations) by patching the agent's update
- Maintaining all DEX ground principles (DDPG base, HER, normalization, etc.)

RL Model Hierarchy:
    BaseAgent → DDPG → DDPGBC → DEX
    
All DEX principles are maintained:
- Base RL: DDPG (Deep Deterministic Policy Gradient)
- Actor-Critic architecture with soft target updates
- Goal-conditioned RL with Hindsight Experience Replay (HER)
- Demonstration guidance (inactive when num_demo=0, but architecture preserved)
- Same hyperparameters: discount=0.99, actor_lr=1e-3, critic_lr=1e-3, etc.
- Same network architecture: hidden_dim=256, normalization, etc.

See DEX_ARCHITECTURE.md for complete details.
"""

from pathlib import Path
from typing import Any

import torch

from dex.trainers.rl_trainer import RLTrainer
from dex.utils.rl_utils import get_env_params
from dex.utils.general_utils import Timer, set_seed_everywhere

from .metaworld_adapter import create_metaworld_env


class MetaWorldDEXTrainer(RLTrainer):
    """Trainer that replaces the default SurRoL env with Meta-World."""

    def _setup_env(self):
        """Use Meta-World instead of gym.make(self.cfg.task)."""
        # Expect cfg.mw.benchmark like "MT10" or a v3 env key.
        bench = getattr(self.cfg, "mw", {}).get("benchmark", "MT10")
        self.train_env = create_metaworld_env(bench, seed=self.cfg.seed)
        self.eval_env = create_metaworld_env(bench, seed=self.cfg.seed + 1000)
        self.env_params = get_env_params(self.train_env, self.cfg)

    def _setup_misc(self):
        """
        Override misc setup:
        - Skip demo loading when num_demo=0
        - Standardize model dir for Meta-World runs
        """
        from dex.utils.rl_utils import init_buffer

        # Demo handling: if demos exist, we can still use them; otherwise, skip.
        if getattr(self.cfg, "num_demo", 0) > 0:
            init_buffer(self.cfg, self.buffer, self.agent, normalize=False)
            init_buffer(self.cfg, self.demo_buffer, self.agent, normalize=True)

        if self.is_chef:
            self.model_dir = self.work_dir / "model"
            self.model_dir.mkdir(parents=True, exist_ok=True)
            # Clean old models
            for file in self.model_dir.iterdir():
                file.unlink()

        self.device = torch.device(self.cfg.device)
        self.timer = Timer()
        self._global_step = 0
        self._global_episode = 0
        set_seed_everywhere(self.cfg.seed)

    def _setup_agent(self):
        """
        Use the base RLTrainer agent setup, then patch update() so that
        an empty demo_buffer falls back to using replay_buffer only.
        """
        from dex.agents.factory import make_agent

        self.agent = make_agent(self.env_params, self.buffer_sampler, self.cfg.agent)

        # If no demonstrations are used, patch update() to ignore demo_buffer.
        if getattr(self.cfg, "num_demo", 0) == 0:
            original_update = self.agent.update

            def update_with_no_demo(replay_buffer, demo_buffer):
                if hasattr(demo_buffer, "current_size") and demo_buffer.current_size == 0:
                    return original_update(replay_buffer, replay_buffer)
                return original_update(replay_buffer, demo_buffer)

            self.agent.update = update_with_no_demo  # type: ignore[assignment]


