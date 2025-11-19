"""
Training script for DEX-BlackDROPS-WhiteBox hybrid approach.

Architecture:
- Base Model: DEX (Demonstration-guided EXploration)
- Phase 1 (0-750): DEX + BlackDROPS (pure exploration)
- Phase 2 (750-1000): Gradual transition (BlackDROPS down, WhiteBox up over 250 episodes)
- Phase 3 (1000-1500): DEX + WhiteBox (physics-guided refinement)
- Phase 4 (1500+): Fine-tuning to 90%+ Mean SR

Key Features:
- Gradual Activation: Smooth 250-episode transition from exploration to physics guidance
- Soft Correction: 25% correction blend for all action components (position, orientation, gripper)
- Fallback Mechanism: Automatically falls back to DEX-only if performance drops > 5%
- Target Performance: 90%+ Mean SR after episode 1500+

See WHITEBOX_STRATEGY_PLAN.md for detailed strategy documentation.
"""

import hydra
from omegaconf import OmegaConf
import os
import torch
from pathlib import Path
from dex.trainers.rl_trainer import RLTrainer


@hydra.main(version_base=None, config_path="../dex/configs", config_name="train")
def main(cfg):
    # Automatically load dex_blackdrops_whitebox agent config if not correctly specified
    if not hasattr(cfg, 'agent') or cfg.agent.name != 'DEX-BlackDROPS-WhiteBox':
        # Load the correct agent config file
        try:
            # Get the project root (parent of dex directory)
            script_dir = Path(__file__).parent
            agent_config_path = script_dir / "dex" / "configs" / "agent" / "dex_blackdrops_whitebox.yaml"
            if agent_config_path.exists():
                agent_cfg = OmegaConf.load(agent_config_path)
                cfg.agent = agent_cfg
                print("✓ Automatically loaded agent=dex_blackdrops_whitebox config")
            else:
                raise FileNotFoundError(f"Config file not found: {agent_config_path}")
        except Exception as e:
            print(f"✗ Error loading agent config: {e}")
            print("\nPlease use the correct command:")
            print("  python train_dex_blackdrops_whitebox.py agent=dex_blackdrops_whitebox task=...")
            print("\nNote: Use agent=dex_blackdrops_whitebox (matching config filename)")
            if hasattr(cfg, 'agent'):
                # Fallback: try to set the name if agent config exists
                cfg.agent.name = 'DEX-BlackDROPS-WhiteBox'
            else:
                raise ValueError("Agent config not found. Use: agent=dex_blackdrops_whitebox")
    
    # Set task name in agent config for task-specific physics
    if hasattr(cfg, 'task'):
        from omegaconf import OmegaConf
        OmegaConf.set_struct(cfg.agent, False)
        cfg.agent.task_name = cfg.task
    
    # Auto-detect device: use CPU if CUDA not available
    if 'cuda' in cfg.device.lower() and not torch.cuda.is_available():
        print(f"CUDA not available. Switching from {cfg.device} to CPU.")
        cfg.device = 'cpu'
    
    # Add postfix for separate logging directories
    if cfg.postfix is None:
        cfg.postfix = "whitebox"
    elif "whitebox" not in str(cfg.postfix):
        cfg.postfix = f"{cfg.postfix}_whitebox"
    
    # Set WandB to False by default (can be overridden via command line)
    # Check command line overrides first
    import sys
    use_wb_override = any('use_wb=True' in arg for arg in sys.argv)
    if not use_wb_override:
        cfg.use_wb = False
    
    # Set WandB project name separately if using wandb
    if cfg.use_wb:
        original_project = cfg.project_name if hasattr(cfg, 'project_name') else "dex"
        cfg.project_name = f"{original_project}_whitebox"
    
    print(f"Using device: {cfg.device}")
    print(f"Training with DEX + BlackDROPS + Half White Box method")
    print(f"Task: {cfg.task}")
    print(f"WandB enabled: {cfg.use_wb}")
    print(f"WhiteBox enabled: {cfg.agent.whitebox.enabled if hasattr(cfg.agent, 'whitebox') else 'N/A'}")
    
    # Print phased training configuration
    if hasattr(cfg.agent, 'whitebox') and hasattr(cfg.agent.whitebox, 'phased_training'):
        phased = cfg.agent.whitebox.phased_training
        if phased.get('enabled', False):
            print(f"\n=== Phased Training Configuration ===")
            print(f"Phase 1 (0-{phased.get('phase1_end_episode', 750)}): DEX + BlackDROPS (exploration)")
            print(f"Phase 2 ({phased.get('phase1_end_episode', 750)}-{phased.get('phase2_end_episode', 1000)}): Gradual transition")
            print(f"Phase 3 ({phased.get('phase2_end_episode', 1000)}-{phased.get('phase3_end_episode', 1500)}): DEX + WhiteBox (refinement)")
            print(f"Phase 4 ({phased.get('phase3_end_episode', 1500)}+): Fine-tuning (target: 90%+ Mean SR)")
            if phased.get('fallback_enabled', True):
                print(f"Fallback: Enabled (threshold: {phased.get('fallback_threshold', 0.05):.1%})")
            print("=" * 40)
    
    exp = RLTrainer(cfg)
    exp.train()


if __name__ == "__main__":
    main()

