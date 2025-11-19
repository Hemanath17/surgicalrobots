"""
Training script for all models (DEX, DEX-BlackDROPS, DEX-BlackDROPS-WhiteBox) on all tasks.
Trains NeedlePick-v0, PegTransfer-v0, and GauzeRetrieve-v0 sequentially.

Usage:
    # Train DEX-BlackDROPS-WhiteBox on all tasks (default)
    python alltrain_models.py --model dex_blackdrops_whitebox
    
    # Train DEX on all tasks
    python alltrain_models.py --model dex
    
    # Train DEX-BlackDROPS on specific tasks
    python alltrain_models.py --model dex_blackdrops --tasks NeedlePick-v0 PegTransfer-v0
    
    # Train with multiple seeds
    python alltrain_models.py --model dex_blackdrops_whitebox --seeds 1 2 3
"""

import hydra
from omegaconf import OmegaConf, DictConfig
import os
import sys
import torch
import argparse
from pathlib import Path
from dex.trainers.rl_trainer import RLTrainer


# Default tasks to train
DEFAULT_TASKS = ['NeedlePick-v0', 'PegTransfer-v0', 'GauzeRetrieve-v0']

# Model name mapping: user input -> config filename -> display name
MODEL_CONFIGS = {
    'dex': {
        'config_file': 'dex.yaml',
        'display_name': 'DEX',
        'postfix': None,
        'wandb_project': 'dex'
    },
    'dex_blackdrops': {
        'config_file': 'dex_blackdrops.yaml',
        'display_name': 'DEX-BlackDROPS',
        'postfix': 'blackdrops',
        'wandb_project': 'dex_blackdrops'
    },
    'dex_blackdrops_whitebox': {
        'config_file': 'dex_blackdrops_whitebox.yaml',
        'display_name': 'DEX-BlackDROPS-WhiteBox',
        'postfix': 'whitebox',
        'wandb_project': 'dex_whitebox'
    }
}


def load_agent_config(model_name: str, script_dir: Path) -> DictConfig:
    """
    Load agent configuration based on model name.
    
    Args:
        model_name: Model name (dex, dex_blackdrops, dex_blackdrops_whitebox)
        script_dir: Script directory path
    
    Returns:
        Agent configuration
    """
    if model_name not in MODEL_CONFIGS:
        available = ', '.join(MODEL_CONFIGS.keys())
        raise ValueError(f"Unknown model: {model_name}. Available models: {available}")
    
    model_info = MODEL_CONFIGS[model_name]
    agent_config_path = script_dir / "dex" / "configs" / "agent" / model_info['config_file']
    
    if not agent_config_path.exists():
        raise FileNotFoundError(f"Config file not found: {agent_config_path}")
    
    agent_cfg = OmegaConf.load(agent_config_path)
    return agent_cfg, model_info


def train_task(cfg: DictConfig, task: str, seed: int, num_demo: int, model_info: dict):
    """
    Train a single task with the specified model.
    
    Args:
        cfg: Base configuration
        task: Task name (e.g., 'NeedlePick-v0')
        seed: Random seed
        num_demo: Number of demonstrations
        model_info: Model information dictionary
    """
    print("\n" + "="*80)
    print(f"Starting training for: {task}")
    print(f"Model: {model_info['display_name']}")
    print(f"Seed: {seed}, Demos: {num_demo}")
    print("="*80)
    
    # Create a copy of config for this task
    task_cfg = OmegaConf.structured(cfg)
    
    # Set task-specific parameters
    task_cfg.task = task
    task_cfg.seed = seed
    task_cfg.num_demo = num_demo
    
    # Set task name in agent config for task-specific physics (if applicable)
    if hasattr(task_cfg, 'agent'):
        OmegaConf.set_struct(task_cfg.agent, False)
        task_cfg.agent.task_name = task
    
    # Auto-detect device: use CPU if CUDA not available
    if 'cuda' in task_cfg.device.lower() and not torch.cuda.is_available():
        print(f"CUDA not available. Switching from {task_cfg.device} to CPU.")
        task_cfg.device = 'cpu'
    
    # Add postfix for separate logging directories
    if model_info['postfix']:
        if task_cfg.postfix is None:
            task_cfg.postfix = model_info['postfix']
        elif model_info['postfix'] not in str(task_cfg.postfix):
            task_cfg.postfix = f"{task_cfg.postfix}_{model_info['postfix']}"
    
    # Set WandB project name separately if using wandb
    if task_cfg.use_wb:
        task_cfg.project_name = model_info['wandb_project']
    
    print(f"Using device: {task_cfg.device}")
    print(f"Training with {model_info['display_name']} method")
    print(f"Task: {task_cfg.task}")
    print(f"WandB enabled: {task_cfg.use_wb}")
    
    # Print model-specific info
    if 'whitebox' in model_info['display_name'].lower():
        if hasattr(task_cfg.agent, 'whitebox'):
            print(f"WhiteBox enabled: {task_cfg.agent.whitebox.enabled}")
    
    try:
        exp = RLTrainer(task_cfg)
        exp.train()
        print(f"\n✓ Successfully completed training for {task}")
        return True
    except Exception as e:
        print(f"\n✗ Error during training for {task}: {e}")
        import traceback
        traceback.print_exc()
        return False


@hydra.main(version_base=None, config_path="./dex/configs", config_name="train")
def main(cfg: DictConfig):
    """
    Main function to train all tasks sequentially with the specified model.
    """
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Train models (DEX, DEX-BlackDROPS, DEX-BlackDROPS-WhiteBox) on all tasks')
    parser.add_argument('--model', type=str, default='dex_blackdrops_whitebox',
                       choices=list(MODEL_CONFIGS.keys()),
                       help=f'Model to train (default: dex_blackdrops_whitebox). Options: {", ".join(MODEL_CONFIGS.keys())}')
    parser.add_argument('--tasks', nargs='+', default=DEFAULT_TASKS,
                       help=f'Tasks to train (default: {DEFAULT_TASKS})')
    parser.add_argument('--seed', type=int, default=None,
                       help='Random seed (default: from config)')
    parser.add_argument('--num-demo', type=int, default=None,
                       help='Number of demonstrations (default: from config)')
    parser.add_argument('--seeds', nargs='+', type=int, default=None,
                       help='Multiple seeds to train (e.g., --seeds 1 2 3)')
    parser.add_argument('--continue-on-error', action='store_true',
                       help='Continue training remaining tasks if one fails (default: ask)')
    
    # Parse known args (Hydra will handle the rest)
    args, unknown = parser.parse_known_args()
    
    # Load agent config based on model selection
    script_dir = Path(__file__).parent
    try:
        agent_cfg, model_info = load_agent_config(args.model, script_dir)
        cfg.agent = agent_cfg
        print(f"✓ Loaded agent config: {model_info['display_name']}")
    except Exception as e:
        print(f"✗ Error loading agent config: {e}")
        sys.exit(1)
    
    # Get parameters from args or config
    tasks = args.tasks
    num_demo = args.num_demo if args.num_demo is not None else cfg.num_demo
    
    # Determine seeds to use
    if args.seeds:
        seeds = args.seeds
    elif args.seed is not None:
        seeds = [args.seed]
    else:
        seeds = [cfg.seed] if hasattr(cfg, 'seed') else [1]
    
    print("\n" + "="*80)
    print(f"{model_info['display_name']} Multi-Task Training")
    print("="*80)
    print(f"Model: {model_info['display_name']}")
    print(f"Tasks to train: {tasks}")
    print(f"Seeds: {seeds}")
    print(f"Demos per task: {num_demo}")
    print(f"Total training runs: {len(tasks) * len(seeds)}")
    print("="*80)
    
    # Track results
    results = {}
    total_runs = len(tasks) * len(seeds)
    current_run = 0
    
    # Train each task with each seed
    for task in tasks:
        results[task] = {}
        for seed in seeds:
            current_run += 1
            print(f"\n[{current_run}/{total_runs}] Training {task} with seed {seed}")
            
            success = train_task(cfg, task, seed, num_demo, model_info)
            results[task][seed] = success
            
            if not success:
                print(f"Warning: Training failed for {task} with seed {seed}")
                if not args.continue_on_error:
                    response = input(f"\nContinue with remaining tasks? (y/n): ")
                    if response.lower() != 'y':
                        print("Stopping training.")
                        break
        else:
            continue
        break
    
    # Print summary
    print("\n" + "="*80)
    print(f"Training Summary - {model_info['display_name']}")
    print("="*80)
    for task in tasks:
        print(f"\n{task}:")
        for seed in seeds:
            status = "✓ Success" if results.get(task, {}).get(seed, False) else "✗ Failed"
            print(f"  Seed {seed}: {status}")
    print("="*80)
    
    # Count successes
    total_success = sum(1 for task in tasks for seed in seeds if results.get(task, {}).get(seed, False))
    print(f"\nTotal: {total_success}/{total_runs} training runs completed successfully")


if __name__ == "__main__":
    main()

