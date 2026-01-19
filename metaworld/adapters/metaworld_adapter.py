"""
Meta-World Environment Adapter

Converts Gymnasium API to Gym API for compatibility with DEX training pipeline.
Handles environment creation, observation/action space conversion, and task management.
"""

import gym
import numpy as np
from typing import Dict, Any, Optional, Tuple


class MetaWorldAdapter(gym.Env):
    """
    Adapter that wraps Meta-World (Gymnasium) environments to work with DEX (Gym) API.
    
    Converts:
    - Gymnasium observation format to Gym dict format
    - Gymnasium action space to Gym action space
    - Gymnasium reset/step signatures to Gym signatures
    """
    
    def __init__(self, metaworld_env):
        """
        Initialize adapter with a Meta-World environment.
        
        Args:
            metaworld_env: Meta-World environment instance (Gymnasium API)
        """
        self.metaworld_env = metaworld_env
        self.observation_space = self._convert_observation_space(metaworld_env.observation_space)
        self.action_space = metaworld_env.action_space
        
        # Extract max episode steps
        if hasattr(metaworld_env, '_max_episode_steps'):
            self._max_episode_steps = metaworld_env._max_episode_steps
        elif hasattr(metaworld_env, 'max_path_length'):
            self._max_episode_steps = metaworld_env.max_path_length
        else:
            self._max_episode_steps = 500  # Default for Meta-World
        
        # Track episode info
        self._episode_length = 0
        self._last_info = {}
    
    def _convert_observation_space(self, obs_space):
        """Convert Gymnasium observation space to Gym dict space."""
        # Meta-World typically returns flat observations
        # We need to convert to dict format: {'observation': ..., 'achieved_goal': ..., 'desired_goal': ...}
        if hasattr(obs_space, 'shape'):
            obs_dim = obs_space.shape[0]
        else:
            obs_dim = obs_space.n if hasattr(obs_space, 'n') else 12
        
        # Create dict observation space
        # For Meta-World, we use the observation as both observation and achieved_goal
        # Desired goal is typically the same as achieved goal for single-task settings
        from gym.spaces import Box, Dict as DictSpace
        return DictSpace({
            'observation': Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32),
            'achieved_goal': Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32),
            'desired_goal': Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32),
        })
    
    def reset(self, **kwargs) -> Dict[str, np.ndarray]:
        """
        Reset environment and return initial observation in Gym format.
        
        Returns:
            Dict with keys: 'observation', 'achieved_goal', 'desired_goal'
        """
        # Meta-World (Gymnasium) reset returns (obs, info)
        obs, info = self.metaworld_env.reset(**kwargs)
        self._episode_length = 0
        self._last_info = info
        
        # Convert to Gym dict format
        obs_dict = self._convert_observation(obs, obs)
        return obs_dict
    
    def step(self, action: np.ndarray) -> Tuple[Dict[str, np.ndarray], float, bool, Dict]:
        """
        Execute one step in the environment.
        
        Args:
            action: Action to execute
        
        Returns:
            Tuple of (observation, reward, done, info)
        """
        # Meta-World (Gymnasium) step returns (obs, reward, terminated, truncated, info)
        result = self.metaworld_env.step(action)
        
        if len(result) == 5:
            obs, reward, terminated, truncated, info = result
            done = terminated or truncated
        else:
            # Fallback for older Gymnasium versions
            obs, reward, done, info = result
        
        self._episode_length += 1
        self._last_info = info
        
        # Convert observation to Gym dict format
        # For Meta-World, we use the observation as both achieved_goal and desired_goal
        # This is a simplification - in practice, you might want to extract actual goals
        obs_dict = self._convert_observation(obs, obs)
        
        return obs_dict, reward, done, info
    
    def _convert_observation(self, obs: np.ndarray, goal: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
        """
        Convert Meta-World observation to Gym dict format.
        
        Args:
            obs: Raw observation from Meta-World
            goal: Goal observation (if None, uses obs)
        
        Returns:
            Dict with 'observation', 'achieved_goal', 'desired_goal'
        """
        if goal is None:
            goal = obs
        
        # Ensure numpy arrays
        obs = np.array(obs, dtype=np.float32)
        goal = np.array(goal, dtype=np.float32)
        
        return {
            'observation': obs,
            'achieved_goal': obs,  # For Meta-World, use obs as achieved goal
            'desired_goal': goal,  # Use provided goal or obs as desired goal
        }
    
    def render(self, mode='human', **kwargs):
        """Render the environment."""
        return self.metaworld_env.render(mode=mode, **kwargs)
    
    def close(self):
        """Close the environment."""
        return self.metaworld_env.close()
    
    @property
    def unwrapped(self):
        """Return the unwrapped environment."""
        return self.metaworld_env


def create_metaworld_env(task_name: str, seed: Optional[int] = None) -> MetaWorldAdapter:
    """
    Create a Meta-World environment wrapped in the adapter.
    
    Args:
        task_name: Name of the Meta-World task (e.g., "MT10", "reach-v2")
        seed: Random seed for environment
    
    Returns:
        MetaWorldAdapter instance
    """
    try:
        # Import the actual metaworld package (not the local metaworld module)
        # Need to import from site-packages directly to avoid local folder conflict
        import importlib.util
        import sys
        from pathlib import Path as PathLib
        
        # Find the actual metaworld package in site-packages
        metaworld_pkg_path = None
        for path in sys.path:
            if 'site-packages' in path or 'dist-packages' in path:
                potential_path = PathLib(path) / 'metaworld'
                if potential_path.exists() and (potential_path / '__init__.py').exists():
                    metaworld_pkg_path = str(potential_path.parent)
                    break
        
        if metaworld_pkg_path:
            # Temporarily modify sys.path to prioritize site-packages
            original_path = sys.path.copy()
            if metaworld_pkg_path in sys.path:
                sys.path.remove(metaworld_pkg_path)
            sys.path.insert(0, metaworld_pkg_path)
        
        try:
            # Import using importlib to load from site-packages
            if metaworld_pkg_path:
                spec = importlib.util.find_spec('metaworld')
                if spec and spec.loader:
                    metaworld = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(metaworld)
                else:
                    import metaworld
            else:
                import metaworld
            
            # Try different import patterns for MT10/MT50
            try:
                MT10 = metaworld.MT10
                MT50 = metaworld.MT50
            except AttributeError:
                try:
                    from metaworld.benchmarks import MT10, MT50
                except ImportError:
                    # Try v2 API
                    import metaworld
                    MT10 = getattr(metaworld, 'MT10', None)
                    MT50 = getattr(metaworld, 'MT50', None)
                    if MT10 is None:
                        raise ImportError("Could not find MT10 or MT50 in metaworld package")
        finally:
            # Restore original path
            if metaworld_pkg_path:
                sys.path = original_path
        
        # Handle MT10/MT50 benchmarks
        if 'mt10' in task_name.lower() or task_name.lower() == 'mt10':
            ml10 = MT10(seed=seed if seed is not None else 1)
            # Get first task for single-task training
            task = ml10.train_tasks[0]
            env = task.build_env()
        elif 'mt50' in task_name.lower() or task_name.lower() == 'mt50':
            ml50 = MT50(seed=seed if seed is not None else 1)
            task = ml50.train_tasks[0]
            env = task.build_env()
        else:
            # Try to create specific task
            # Meta-World v2 task names (e.g., "reach-v2")
            try:
                env = metaworld.envs.ALL_V2_ENVIRONMENTS_GOAL_OBSERVABLE[task_name]()
            except KeyError:
                # Fallback: try to create from task name
                raise ValueError(f"Unknown Meta-World task: {task_name}")
        
        if seed is not None:
            env.seed(seed)
        
        return MetaWorldAdapter(env)
    
    except ImportError:
        raise ImportError(
            "Meta-World is not installed. Install it with: pip install metaworld"
        )
