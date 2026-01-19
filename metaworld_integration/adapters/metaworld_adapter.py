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
        
        # Ensure info dict has 'is_success' key (required by DEX)
        if not isinstance(info, dict):
            info = {}
        if 'is_success' not in info:
            info['is_success'] = False  # Reset always starts with no success
        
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
            obs, reward_dense, terminated, truncated, info = result
            done = terminated or truncated
        else:
            # Fallback for older Gymnasium versions
            obs, reward_dense, done, info = result
        
        self._episode_length += 1
        self._last_info = info
        
        # Ensure info dict has 'is_success' key (required by DEX)
        if not isinstance(info, dict):
            info = {}
        
        # Determine success from Meta-World's info dict
        is_success = False
        if 'success' in info:
            is_success = bool(info['success'])
        elif 'is_success' in info:
            is_success = bool(info['is_success'])
        
        info['is_success'] = is_success
        
        # CRITICAL: Convert Meta-World's dense positive rewards to DEX's sparse reward format
        # DEX expects: success -> 0, failure -> -1 (matching SurRoL format)
        # Meta-World gives: dense positive rewards (~1.2 per step) which get clipped to 0 by DEX
        # Solution: Convert to sparse rewards based on success flag
        if is_success:
            reward = 0.0  # Success: reward = 0 (matching SurRoL/DEX format)
        else:
            reward = -1.0  # Failure: reward = -1 (matching SurRoL/DEX format)
        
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
    
    def compute_reward(self, achieved_goal, desired_goal, info=None):
        """
        Compute reward for goal-conditioned RL (HER).
        Meta-World 3.0's compute_reward has different signature, so we implement our own.
        Returns sparse reward: 0 if goal achieved, -1 otherwise (matching DEX format).
        """
        # Don't call Meta-World's compute_reward - it has different signature
        # Instead, implement our own goal-conditioned reward computation
        
        # Handle both single and batch inputs
        achieved_goal = np.array(achieved_goal, dtype=np.float32)
        desired_goal = np.array(desired_goal, dtype=np.float32)
        
        # Compute distance between achieved and desired goals
        if achieved_goal.ndim == 1:
            distance = np.linalg.norm(achieved_goal - desired_goal)
        else:
            distance = np.linalg.norm(achieved_goal - desired_goal, axis=-1)
        
        # Use success threshold (typically 0.05 for Meta-World)
        threshold = 0.05
        if hasattr(self.metaworld_env, 'success_threshold'):
            threshold = self.metaworld_env.success_threshold
        elif hasattr(self.metaworld_env, 'unwrapped') and hasattr(self.metaworld_env.unwrapped, 'success_threshold'):
            threshold = self.metaworld_env.unwrapped.success_threshold
        
        # Return sparse reward matching DEX format: 0 if achieved, -1 otherwise
        # This matches SurRoL's compute_reward: success -> 0, failure -> -1
        reward = -(distance > threshold).astype(np.float32)
        
        # Ensure proper return type: scalar for single, array for batch
        if achieved_goal.ndim == 1:
            return float(reward)
        return reward
    
    def render(self, mode='human', **kwargs):
        """Render the environment."""
        # Meta-World 3.0 (Gymnasium) uses render_mode attribute
        # Set render_mode before calling render
        if hasattr(self.metaworld_env, 'render_mode'):
            original_mode = self.metaworld_env.render_mode
            self.metaworld_env.render_mode = mode
            try:
                result = self.metaworld_env.render()
                return result
            finally:
                self.metaworld_env.render_mode = original_mode
        else:
            # Fallback: try calling with mode parameter
            try:
                return self.metaworld_env.render(mode=mode, **kwargs)
            except TypeError:
                # If that fails, try without parameters
                return self.metaworld_env.render()
    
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
        # Import the actual metaworld package (now safe since local folder is renamed)
        import metaworld
        try:
            from metaworld import MT10, MT50
        except ImportError:
            # Try alternative import path
            try:
                from metaworld.benchmarks import MT10, MT50
            except ImportError:
                # Try v1 API - MT10/MT50 are classes
                MT10 = getattr(metaworld, 'MT10', None)
                MT50 = getattr(metaworld, 'MT50', None)
                if MT10 is None:
                    raise ImportError("Could not find MT10 or MT50 in metaworld package")
        
        # Handle MT10/MT50 benchmarks
        # Meta-World 3.0 API: Use ALL_V3_ENVIRONMENTS_GOAL_OBSERVABLE
        if 'mt10' in task_name.lower() or task_name.lower() == 'mt10':
            ml10 = MT10(seed=seed if seed is not None else 1)
            # Get first task for single-task training
            task = ml10.train_tasks[0]
            # Meta-World 3.0: Create environment from env_name using ALL_V3_ENVIRONMENTS_GOAL_OBSERVABLE
            env_name = task.env_name
            # Add -goal-observable suffix if not present
            if not env_name.endswith('-goal-observable'):
                env_name_key = f"{env_name}-goal-observable"
            else:
                env_name_key = env_name
            
            if hasattr(metaworld, 'ALL_V3_ENVIRONMENTS_GOAL_OBSERVABLE'):
                env_cls = metaworld.ALL_V3_ENVIRONMENTS_GOAL_OBSERVABLE.get(env_name_key)
                if env_cls is None:
                    raise ValueError(f"Environment {env_name_key} not found in ALL_V3_ENVIRONMENTS_GOAL_OBSERVABLE")
                env = env_cls()
            else:
                raise ImportError("Meta-World 3.0 API not available. Please install metaworld>=3.0.0")
        elif 'mt50' in task_name.lower() or task_name.lower() == 'mt50':
            ml50 = MT50(seed=seed if seed is not None else 1)
            task = ml50.train_tasks[0]
            env_name = task.env_name
            # Add -goal-observable suffix if not present
            if not env_name.endswith('-goal-observable'):
                env_name_key = f"{env_name}-goal-observable"
            else:
                env_name_key = env_name
            
            if hasattr(metaworld, 'ALL_V3_ENVIRONMENTS_GOAL_OBSERVABLE'):
                env_cls = metaworld.ALL_V3_ENVIRONMENTS_GOAL_OBSERVABLE.get(env_name_key)
                if env_cls is None:
                    raise ValueError(f"Environment {env_name_key} not found in ALL_V3_ENVIRONMENTS_GOAL_OBSERVABLE")
                env = env_cls()
            else:
                raise ImportError("Meta-World 3.0 API not available. Please install metaworld>=3.0.0")
        else:
            # Try to create specific task from v3 environments
            try:
                if hasattr(metaworld, 'ALL_V3_ENVIRONMENTS_GOAL_OBSERVABLE'):
                    env_cls = metaworld.ALL_V3_ENVIRONMENTS_GOAL_OBSERVABLE.get(task_name)
                    if env_cls:
                        env = env_cls()
                    else:
                        raise ValueError(f"Unknown Meta-World task: {task_name}")
                else:
                    raise ImportError("Meta-World 3.0 API not available")
            except (KeyError, AttributeError):
                raise ValueError(f"Unknown Meta-World task: {task_name}")
        
        if seed is not None:
            env.seed(seed)
        
        return MetaWorldAdapter(env)
    
    except ImportError:
        raise ImportError(
            "Meta-World is not installed. Install it with: pip install metaworld"
        )
