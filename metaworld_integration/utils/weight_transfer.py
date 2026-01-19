"""
Weight Transfer Utility

Handles loading and transferring pre-trained Meta-World weights to SurRoL fine-tuning.
Supports auto-detection of latest checkpoints and explicit path specification.
"""

import os
import glob
import torch
from pathlib import Path
from typing import Optional, Dict, Any


def find_latest_pretrained_weights(
    base_dir: str,
    benchmark: str = "MT10",
    seed: Optional[int] = None,
    episode: Optional[int] = None,
    prefix: str = "pretrained_metaworld"
) -> Optional[str]:
    """
    Auto-detects the latest pre-trained Meta-World weights.
    
    Args:
        base_dir: Base directory for checkpoints (e.g., "checkpoints/metaworld")
        benchmark: Meta-World benchmark name (e.g., "MT10", "MT50")
        seed: Random seed (if None, finds latest across all seeds)
        episode: Specific episode (if None, finds latest episode)
    
    Returns:
        Path to checkpoint file, or None if not found
    """
    base_path = Path(base_dir) / benchmark
    
    if not base_path.exists():
        return None
    
    # Build search pattern
    if seed is not None and episode is not None:
        # Specific checkpoint
        pattern = f"pretrained_metaworld_seed{seed}_ep{episode}.pth"
        checkpoint_path = base_path / pattern
        if checkpoint_path.exists():
            return str(checkpoint_path)
        return None
    
    # Determine prefix based on benchmark
    if "surrol" in base_dir.lower() or "multi_task" in benchmark.lower():
        prefix = "pretrained_surrol"
    else:
        prefix = "pretrained_metaworld"
    
    # Find all pre-trained checkpoints
    pattern = f"{prefix}_seed*_ep*.pth"
    checkpoints = list(base_path.glob(pattern))
    
    if not checkpoints:
        return None
    
    if seed is not None:
        # Filter by seed
        checkpoints = [c for c in checkpoints if f"_seed{seed}_" in c.name]
    
    if not checkpoints:
        return None
    
    if episode is not None:
        # Filter by episode
        checkpoints = [c for c in checkpoints if f"_ep{episode}.pth" in c.name]
        if checkpoints:
            return str(checkpoints[0])
        return None
    
    # Find latest by episode number
    def extract_episode(path: Path) -> int:
        """Extract episode number from checkpoint filename."""
        try:
            parts = path.stem.split('_ep')
            if len(parts) > 1:
                return int(parts[1])
        except:
            pass
        return -1
    
    latest_checkpoint = max(checkpoints, key=extract_episode)
    return str(latest_checkpoint)


def load_pretrained_weights(
    checkpoint_path: str,
    device: str = "cpu"
) -> Dict[str, Any]:
    """
    Load pre-trained weights from checkpoint file.
    
    Args:
        checkpoint_path: Path to checkpoint file
        device: Device to load weights on
    
    Returns:
        Dictionary containing checkpoint data
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    # PyTorch 2.6+ requires weights_only=False for custom classes (Normalizer, etc.)
    # This is safe since we're loading our own checkpoints
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        # Fallback for older PyTorch versions (< 2.6)
        checkpoint = torch.load(checkpoint_path, map_location=device)
    return checkpoint


def transfer_weights(
    agent,
    checkpoint_path: Optional[str] = None,
    base_dir: str = "checkpoints/metaworld",
    benchmark: str = "MT10",
    seed: Optional[int] = None,
    device: str = "cpu",
    strict: bool = False,
    reset_obs_norm: bool = True,
    reset_goal_norm: bool = True,
    norm_warmup_episodes: Optional[int] = None
) -> bool:
    """
    Transfer pre-trained Meta-World weights to agent.
    
    Args:
        agent: Agent instance to load weights into
        checkpoint_path: Explicit path to checkpoint (if None, auto-detects)
        base_dir: Base directory for checkpoints
        benchmark: Meta-World benchmark name
        seed: Random seed for auto-detection
        device: Device to load weights on
        strict: Whether to strictly match all keys
        reset_obs_norm: If True, re-initialize observation normalizer (prevents MetaWorld stats leak)
        reset_goal_norm: If True, re-initialize goal normalizer (prevents MetaWorld stats leak)
        norm_warmup_episodes: Number of episodes for normalizer re-accumulation (None = use config)
    
    Returns:
        True if weights were loaded successfully, False otherwise
    """
    # Auto-detect checkpoint if not provided
    if checkpoint_path is None:
        checkpoint_path = find_latest_pretrained_weights(
            base_dir=base_dir,
            benchmark=benchmark,
            seed=seed
        )
        
        if checkpoint_path is None:
            print(f"Warning: No pre-trained weights found in {base_dir}/{benchmark}")
            return False
    
    # Load checkpoint
    try:
        checkpoint = load_pretrained_weights(checkpoint_path, device=device)
        print(f"Loading pre-trained weights from: {checkpoint_path}")
    except Exception as e:
        print(f"Error loading checkpoint: {e}")
        return False
    
    # Transfer weights
    try:
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint
        
        # Get layer freezing config (fully config-driven, no hard-coded task names)
        freeze_early_layers = False
        num_frozen_layers = 0
        if hasattr(agent, '_agent_cfg'):
            # Get metaworld_finetuning config from agent config
            # Check both direct metaworld_finetuning and task-specific paths
            metaworld_cfg = agent._agent_cfg.get('metaworld_finetuning', None)
            if not metaworld_cfg:
                # Try task-specific path
                task_specific = agent._agent_cfg.get('task_specific_hyperparameters', {})
                # Try to find task config by matching task name (config-driven, not hard-coded)
                task_name = getattr(agent, 'task_name', '').lower().replace('-', '_').replace(' ', '_')
                for task_key, task_cfg in task_specific.items():
                    # Check if task name matches (flexible matching)
                    if task_key in task_name or task_name in task_key:
                        metaworld_cfg = task_cfg.get('metaworld_finetuning', None)
                        if metaworld_cfg:
                            break
            
            if metaworld_cfg and metaworld_cfg.get('enabled', False):
                freeze_early_layers = metaworld_cfg.get('freeze_early_layers', False)
                num_frozen_layers = metaworld_cfg.get('num_frozen_layers', 0)
        
        # Load actor and critic weights (with partial matching for different architectures)
        # Extract only actor and critic weights to avoid loading normalizers
        actor_critic_state_dict = {}
        for key, value in state_dict.items():
            if key.startswith('actor.') or key.startswith('critic.'):
                actor_critic_state_dict[key] = value
        
        missing_keys, unexpected_keys = agent.load_state_dict(actor_critic_state_dict, strict=strict)
        
        if missing_keys:
            print(f"Warning: Missing keys in checkpoint: {missing_keys[:5]}...")
        if unexpected_keys:
            print(f"Warning: Unexpected keys in checkpoint: {unexpected_keys[:5]}...")
        
        # Freeze early layers if enabled (fully config-driven)
        if freeze_early_layers and num_frozen_layers > 0:
            print(f"Freezing first {num_frozen_layers} layers of actor and critic (config-driven)")
            # Freeze actor layers
            for i, layer in enumerate(agent.actor.net):
                if i < num_frozen_layers * 2:  # Each layer has Linear + ReLU (2 components)
                    if hasattr(layer, 'weight'):
                        layer.weight.requires_grad = False
                        if hasattr(layer, 'bias') and layer.bias is not None:
                            layer.bias.requires_grad = False
            # Freeze critic layers
            for i, layer in enumerate(agent.critic.net):
                if i < num_frozen_layers * 2:  # Each layer has Linear + ReLU (2 components)
                    if hasattr(layer, 'weight'):
                        layer.weight.requires_grad = False
                        if hasattr(layer, 'bias') and layer.bias is not None:
                            layer.bias.requires_grad = False
        
        # Handle normalizers: optionally reset to prevent MetaWorld stats leak
        # Get config for normalizer reset (from metaworld_finetuning or defaults)
        if hasattr(agent, '_agent_cfg'):
            metaworld_cfg = agent._agent_cfg.get('metaworld_finetuning', {})
            if not metaworld_cfg:
                # Try task-specific path
                task_specific = agent._agent_cfg.get('task_specific_hyperparameters', {})
                task_name = getattr(agent, 'task_name', '').lower().replace('-', '_').replace(' ', '_')
                for task_key, task_cfg in task_specific.items():
                    if task_key in task_name or task_name in task_key:
                        metaworld_cfg = task_cfg.get('metaworld_finetuning', {})
                        if metaworld_cfg:
                            break
            
            # Override with config if available
            reset_obs_norm = metaworld_cfg.get('reset_obs_norm', reset_obs_norm)
            reset_goal_norm = metaworld_cfg.get('reset_goal_norm', reset_goal_norm)
            if norm_warmup_episodes is None:
                norm_warmup_episodes = metaworld_cfg.get('norm_warmup_episodes', None)
        
        # Reset observation normalizer if configured
        if reset_obs_norm and hasattr(agent, 'o_norm'):
            # Re-initialize observation normalizer
            try:
                from dex.components.normalizer import Normalizer
            except ImportError:
                # Fallback: try sys.path manipulation
                import sys
                import os
                dex_root = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'dex')
                if dex_root not in sys.path:
                    sys.path.insert(0, dex_root)
                from components.normalizer import Normalizer
            
            dimo = agent.o_norm.size
            norm_clip = getattr(agent, 'norm_clip', 5.0)
            norm_eps = getattr(agent, 'norm_eps', 0.01)
            agent.o_norm = Normalizer(
                size=dimo,
                eps=norm_eps,
                default_clip_range=norm_clip
            )
            print(f"Re-initialized observation normalizer (prevents MetaWorld stats leak)")
        elif 'o_norm' in checkpoint and not reset_obs_norm:
            # Transfer normalizer if reset is disabled (legacy behavior)
            agent.o_norm = checkpoint['o_norm']
            print(f"Transferred observation normalizer from checkpoint")
        
        # Reset goal normalizer if configured
        if reset_goal_norm and hasattr(agent, 'g_norm'):
            # Re-initialize goal normalizer
            try:
                from dex.components.normalizer import Normalizer
            except ImportError:
                # Fallback: try sys.path manipulation
                import sys
                import os
                dex_root = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'dex')
                if dex_root not in sys.path:
                    sys.path.insert(0, dex_root)
                from components.normalizer import Normalizer
            
            dimg = agent.g_norm.size
            norm_clip = getattr(agent, 'norm_clip', 5.0)
            norm_eps = getattr(agent, 'norm_eps', 0.01)
            agent.g_norm = Normalizer(
                size=dimg,
                eps=norm_eps,
                default_clip_range=norm_clip
            )
            print(f"Re-initialized goal normalizer (prevents MetaWorld stats leak)")
        elif 'g_norm' in checkpoint and not reset_goal_norm:
            # Transfer normalizer if reset is disabled (legacy behavior)
            agent.g_norm = checkpoint['g_norm']
            print(f"Transferred goal normalizer from checkpoint")
        
        # Store warm-up episodes for normalizer re-accumulation
        if norm_warmup_episodes is not None and hasattr(agent, '_agent_cfg'):
            if not hasattr(agent, '_norm_warmup_episodes'):
                agent._norm_warmup_episodes = norm_warmup_episodes
                agent._norm_warmup_episode_count = 0
                print(f"Normalizer warm-up period: {norm_warmup_episodes} episodes for re-accumulation")
        
        print(f"Successfully loaded pre-trained weights from: {checkpoint_path}")
        return True
    
    except Exception as e:
        print(f"Error transferring weights: {e}")
        return False


def save_pretrained_weights(
    agent,
    save_dir: str,
    benchmark: str = "MT10",
    seed: int = 1,
    episode: int = 1000,
    score: Optional[float] = None,
    prefix: Optional[str] = None
) -> str:
    """
    Save pre-trained weights with standardized naming.
    
    Args:
        agent: Agent instance to save
        save_dir: Directory to save checkpoint
        benchmark: Meta-World benchmark name
        seed: Random seed
        episode: Episode number
        score: Success rate or score (optional)
    
    Returns:
        Path to saved checkpoint file
    """
    save_path = Path(save_dir) / benchmark
    save_path.mkdir(parents=True, exist_ok=True)
    
    # Determine prefix
    if prefix is None:
        if "surrol" in save_dir.lower() or "multi_task" in benchmark.lower():
            prefix = "pretrained_surrol"
        else:
            prefix = "pretrained_metaworld"
    
    checkpoint_name = f"{prefix}_seed{seed}_ep{episode}.pth"
    checkpoint_path = save_path / checkpoint_name
    
    # Prepare checkpoint data
    checkpoint = {
        'state_dict': agent.state_dict(),
        'episode': episode,
        'seed': seed,
        'benchmark': benchmark,
    }
    
    if score is not None:
        checkpoint['score'] = score
    
    # Save normalizers if available
    if hasattr(agent, 'g_norm'):
        checkpoint['g_norm'] = agent.g_norm
    if hasattr(agent, 'o_norm'):
        checkpoint['o_norm'] = agent.o_norm
    
    torch.save(checkpoint, checkpoint_path)
    print(f"Saved pre-trained weights to: {checkpoint_path}")
    
    return str(checkpoint_path)
