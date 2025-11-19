"""
Training script for DEX-BlackDROPS hybrid approach for tissue manipulation tasks.
Uses separate logging directories to distinguish from vanilla DEX and needle-only tasks.
Supports both tissue manipulation (GauzeRetrieve-v0) and 3-arm needle handling (NeedleRegrasp-v0).

Usage:
    # Activate conda environment first (recommended for seeing logs)
    conda activate dex
    
    # Train on 3-arm needle handling (NeedleRegrasp-v0)
    python train_tissue_dex_blackdrops.py task=NeedleRegrasp-v0 agent=dex_blackdrops use_wb=True num_demo=100
    
    # Train on tissue manipulation (GauzeRetrieve-v0)
    python train_tissue_dex_blackdrops.py task=GauzeRetrieve-v0 agent=dex_blackdrops use_wb=True num_demo=100
    
    Note: 
    - Use agent=dex_blackdrops (matching config filename), not agent=DEX-BlackDROPS
    - Training logs will appear in the terminal in real-time
    - For best results, activate conda environment before running (don't use 'conda run')
"""

import sys
import os

# Force Python to use unbuffered mode for immediate log visibility
# This ensures training logs appear in real-time in the terminal
os.environ['PYTHONUNBUFFERED'] = '1'

# Reopen stdout/stderr in unbuffered mode if possible
try:
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
except (AttributeError, ValueError):
    # Fallback for older Python versions
    pass

import hydra
from omegaconf import OmegaConf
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
            print("  python train_tissue_dex_blackdrops.py agent=dex_blackdrops task=...")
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
    
    # Identify task type for logging
    if cfg.task == 'NeedleRegrasp-v0':
        print("=" * 60)
        print("Training on NeedleRegrasp-v0 (BIMANUAL - Both PSM1 and PSM2 arms)")
        print("Action Space: 10 dimensions (5 per arm)")
        print("The framework will automatically coordinate both arms.")
        print("=" * 60)
        task_type = "3arm_needle"
    elif cfg.task == 'GauzeRetrieve-v0':
        print("Training on GauzeRetrieve-v0 (tissue manipulation - single arm)")
        task_type = "tissue"
    else:
        print(f"Training on {cfg.task}")
        task_type = "tissue"
    
    # Add postfix for separate logging directories
    if cfg.postfix is None:
        cfg.postfix = f"tissue_{task_type}_blackdrops"
    elif "blackdrops" not in str(cfg.postfix):
        cfg.postfix = f"{cfg.postfix}_tissue_blackdrops"
    elif "tissue" not in str(cfg.postfix):
        cfg.postfix = f"{cfg.postfix}_tissue"
    
    # Set WandB project name separately if using wandb
    if cfg.use_wb:
        original_project = cfg.project_name if hasattr(cfg, 'project_name') else "dex"
        cfg.project_name = f"{original_project}_tissue_blackdrops"
    
    print(f"Using device: {cfg.device}")
    print(f"Training task: {cfg.task}")
    print(f"Postfix: {cfg.postfix}")
    print(f"Agent: {cfg.agent.name}")
    print("\n" + "=" * 60)
    print("Starting training - logs will appear below:")
    print("=" * 60 + "\n")
    sys.stdout.flush()  # Ensure initial messages are visible
    
    exp = RLTrainer(cfg)
    exp.train()


if __name__ == "__main__":
    main()

