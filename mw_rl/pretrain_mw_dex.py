"""
Meta-World pre-training script for plain DEX (self-contained in mw_rl).

This runs DEX on a Meta-World benchmark (e.g., MT10) for a configurable number
of steps and saves a checkpoint that can be reused for fine-tuning.
"""

from pathlib import Path
import sys
from datetime import datetime

import hydra
from omegaconf import OmegaConf
import torch

# Ensure local package imports work when run as a script
THIS_DIR = Path(__file__).parent.resolve()
PROJECT_ROOT = THIS_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mw_rl.trainer_mw_dex import MetaWorldDEXTrainer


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
            print("✓ Loaded agent=dex config for pre-training")
        else:
            if not hasattr(cfg, "agent"):
                cfg.agent = OmegaConf.create()
            cfg.agent.name = "DEX"
            print("⚠ Using existing cfg.agent with name='DEX' (dex.yaml not found)")

    # Meta-World benchmark/task selection (under cfg.mw)
    if "mw" not in cfg:
        cfg.mw = OmegaConf.create()
    if "benchmark" not in cfg.mw:
        cfg.mw.benchmark = "MT10"

    # Override top-level task name for clarity
    cfg.task = f"MetaWorld-{cfg.mw.benchmark}"

    # Pre-training specific defaults
    cfg.num_demo = 0

    # If n_train_steps is at the SurRoL default, bump it for pre-training
    # Use same number of steps as training script (2000 episodes, 50 steps each)
    default_steps = 100_001
    if "n_train_steps" not in cfg or cfg.n_train_steps == default_steps:
        max_timesteps = 50  # DEX uses 50 steps per episode
        n_episodes = 2000  # Match training script (2000 episodes)
        cfg.n_train_steps = n_episodes * max_timesteps

    # Device auto-detection
    if "cuda" in cfg.device.lower() and not torch.cuda.is_available():
        print(f"CUDA not available. Switching from {cfg.device} to cpu.")
        cfg.device = "cpu"

    # Logging postfix for pre-training runs
    if getattr(cfg, "postfix", None) is None:
        cfg.postfix = "metaworld_pretrain_dex"
    elif "metaworld" not in str(cfg.postfix):
        cfg.postfix = f"{cfg.postfix}_metaworld_pretrain_dex"

    # Disable WandB by default for pre-training
    if not any("use_wb=True" in arg for arg in sys.argv):
        cfg.use_wb = False

    print("=" * 70)
    print("Meta-World DEX Pre-Training (mw_rl)")
    print("=" * 70)
    print(f"Benchmark: {cfg.mw.benchmark}")
    print(f"Task: {cfg.task}")
    print(f"Seed: {cfg.seed}")
    print(f"Training Steps: {cfg.n_train_steps}")
    print(f"Device: {cfg.device}")
    print(f"Agent: {cfg.agent.name}")
    print(f"Use WandB: {cfg.use_wb}")
    print("=" * 70)

    # Trainer based on MetaWorldDEXTrainer, with checkpoint saving
    class MetaWorldPretrainTrainer(MetaWorldDEXTrainer):
        def train(self):
            super().train()
            if self.is_chef:
                bench = cfg.mw.benchmark
                ckpt_root = PROJECT_ROOT / "checkpoints" / "metaworld" / bench
                ckpt_root.mkdir(parents=True, exist_ok=True)

                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                ckpt_path = ckpt_root / f"dex_metaworld_pretrain_seed{cfg.seed}_{timestamp}.pth"

                torch.save(
                    {
                        "agent_state_dict": self.agent.state_dict(),
                        "cfg": OmegaConf.to_container(cfg, resolve=True),
                    },
                    ckpt_path,
                )

                print("=" * 70)
                print("Pre-training complete.")
                print(f"Checkpoint saved to: {ckpt_path}")
                print("=" * 70)

    exp = MetaWorldPretrainTrainer(cfg)
    exp.train()


if __name__ == "__main__":
    main()


