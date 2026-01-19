"""
Entry script: train plain DEX on Meta-World (self-contained in mw_rl).

Usage examples (from project root `DEX/DEX`):

    python -m mw_rl.train_mw_dex mw.benchmark=MT10 seed=1
    python -m mw_rl.train_mw_dex mw.benchmark=MT10 seed=1 n_train_steps=500000
"""

from pathlib import Path
import sys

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

    # Default: use DEX agent (no BlackDROPS / WhiteBox)
    if not hasattr(cfg, "agent") or cfg.agent.name != "DEX":
        # Try to load DEX agent config if available
        agent_cfg_path = PROJECT_ROOT / "dex" / "configs" / "agent" / "dex.yaml"
        if agent_cfg_path.exists():
            agent_cfg = OmegaConf.load(agent_cfg_path)
            cfg.agent = agent_cfg
            print("✓ Loaded agent=dex config")
        else:
            # Fallback: just set name, assume base config already roughly matches
            if not hasattr(cfg, "agent"):
                cfg.agent = OmegaConf.create()
            cfg.agent.name = "DEX"
            print("⚠ Using existing cfg.agent with name='DEX' (dex.yaml not found)")

    # Meta-World benchmark/task selection (self-contained under cfg.mw)
    if "mw" not in cfg:
        cfg.mw = OmegaConf.create()
    if "benchmark" not in cfg.mw:
        cfg.mw.benchmark = "MT10"

    # Override top-level task name for logging clarity
    cfg.task = f"MetaWorld-{cfg.mw.benchmark}"

    # No demonstrations for Meta-World by default
    if "num_demo" not in cfg:
        cfg.num_demo = 0

    # If n_train_steps is still at the SurRoL default, bump to ~2000 episodes
    # using 50 steps per episode (DEX standard).
    default_steps = 100_001
    if "n_train_steps" not in cfg or cfg.n_train_steps == default_steps:
        max_timesteps = 50  # DEX uses 50 steps per episode
        n_episodes = 2000
        cfg.n_train_steps = n_episodes * max_timesteps

    # Device auto-detection
    if "cuda" in cfg.device.lower() and not torch.cuda.is_available():
        print(f"CUDA not available. Switching from {cfg.device} to cpu.")
        cfg.device = "cpu"

    # Logging postfix to separate Meta-World runs
    if getattr(cfg, "postfix", None) is None:
        cfg.postfix = "metaworld_dex"
    elif "metaworld" not in str(cfg.postfix):
        cfg.postfix = f"{cfg.postfix}_metaworld_dex"

    # Disable WandB by default; can be overridden via CLI: use_wb=True
    if not any("use_wb=True" in arg for arg in sys.argv):
        cfg.use_wb = False

    print("=" * 70)
    print("Meta-World DEX Training (mw_rl)")
    print("=" * 70)
    print(f"Benchmark: {cfg.mw.benchmark}")
    print(f"Task: {cfg.task}")
    print(f"Seed: {cfg.seed}")
    print(f"Training Steps: {cfg.n_train_steps}")
    print(f"Device: {cfg.device}")
    print(f"Agent: {cfg.agent.name}")
    print(f"Use WandB: {cfg.use_wb}")
    print("=" * 70)

    exp = MetaWorldDEXTrainer(cfg)
    exp.train()


if __name__ == "__main__":
    main()


