"""
Training script for DEX-BlackDROPS hybrid approach.
Uses separate logging directories to distinguish from vanilla DEX.
"""

import hydra
from omegaconf import OmegaConf
import os
import torch
from pathlib import Path
from dex.trainers.rl_trainer import RLTrainer


@hydra.main(version_base=None, config_path="./dex/configs", config_name="train")
def main(cfg):
    # Automatically load dex_blackdrops agent config if not correctly specified
    # Hydra uses config filenames, so use agent=dex_blackdrops (not DEX-BlackDROPS)
    if not hasattr(cfg, 'agent') or cfg.agent.name != 'DEX-BlackDROPS':
        # Load the correct agent config file
        try:
            # Get the project root (parent of dex directory)
            script_dir = Path(__file__).parent
            agent_config_path = script_dir / "dex" / "configs" / "agent" / "dex_blackdrops.yaml"
            if agent_config_path.exists():
                agent_cfg = OmegaConf.load(agent_config_path)
                cfg.agent = agent_cfg
                print("✓ Automatically loaded agent=dex_blackdrops config")
            else:
                raise FileNotFoundError(f"Config file not found: {agent_config_path}")
        except Exception as e:
            print(f"✗ Error loading agent config: {e}")
            print("\nPlease use the correct command:")
            print("  python train_dex_blackdrops.py agent=dex_blackdrops task=...")
            print("\nNote: Use agent=dex_blackdrops (matching config filename), not agent=DEX-BlackDROPS")
            if hasattr(cfg, 'agent'):
                # Fallback: try to set the name if agent config exists
                cfg.agent.name = 'DEX-BlackDROPS'
            else:
                raise ValueError("Agent config not found. Use: agent=dex_blackdrops")
    
    # Auto-detect device: use CPU if CUDA not available
    if 'cuda' in cfg.device.lower() and not torch.cuda.is_available():
        print(f"CUDA not available. Switching from {cfg.device} to CPU.")
        cfg.device = 'cpu'
    
    # Add postfix for separate logging directories
    if cfg.postfix is None:
        cfg.postfix = "blackdrops"
    elif "blackdrops" not in str(cfg.postfix):
        cfg.postfix = f"{cfg.postfix}_blackdrops"
    
    # Set WandB to False by default (can be overridden via command line)
    # Check command line overrides first
    import sys
    use_wb_override = any('use_wb=True' in arg for arg in sys.argv)
    if not use_wb_override:
        cfg.use_wb = False
    
    # Set WandB project name separately if using wandb
    if cfg.use_wb:
        original_project = cfg.project_name if hasattr(cfg, 'project_name') else "dex"
        cfg.project_name = f"{original_project}_blackdrops"
    
    print(f"Using device: {cfg.device}")
    print(f"WandB enabled: {cfg.use_wb}")
    exp = RLTrainer(cfg)
    exp.train()


if __name__ == "__main__":
    main()

