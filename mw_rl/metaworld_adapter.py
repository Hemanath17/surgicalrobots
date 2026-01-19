"""
Meta-World Environment Adapter (self-contained for mw_rl).

This is a local copy/simplification of the MetaWorld adapter logic, so that
Meta-World integration lives entirely inside the mw_rl package and does not
depend on metaworld_integration/*.
"""

import gym
import numpy as np
from typing import Optional, Dict, Any, Tuple


class MetaWorldAdapter(gym.Env):
    """
    Adapter that wraps Meta-World (Gymnasium) environments to work with the
    DEX training pipeline (which expects a Gym-style dict observation:
    {observation, achieved_goal, desired_goal}).
    """

    def __init__(self, metaworld_env):
        """
        Args:
            metaworld_env: A Meta-World environment instance (Gymnasium API).
        """
        self.metaworld_env = metaworld_env
        self.observation_space = self._convert_observation_space(
            metaworld_env.observation_space
        )
        self.action_space = metaworld_env.action_space

        # Episode length handling - limit to 50 steps for DEX
        # Override MetaWorld's default 500 steps to match DEX expectations
        self._max_episode_steps = 50
        self._episode_length = 0
        self._last_info: Dict[str, Any] = {}

    def _convert_observation_space(self, obs_space):
        """Convert Meta-World observation space to a Gym Dict space."""
        if hasattr(obs_space, "shape"):
            obs_dim = obs_space.shape[0]
        else:
            obs_dim = getattr(obs_space, "n", 12)

        from gym.spaces import Box, Dict as DictSpace

        return DictSpace(
            {
                "observation": Box(
                    low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
                ),
                "achieved_goal": Box(
                    low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
                ),
                "desired_goal": Box(
                    low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
                ),
            }
        )

    def reset(self, **kwargs) -> Dict[str, np.ndarray]:
        """Reset environment and return initial dict observation."""
        obs, info = self.metaworld_env.reset(**kwargs)
        self._episode_length = 0

        if not isinstance(info, dict):
            info = {}
        if "is_success" not in info:
            info["is_success"] = False

        self._last_info = info
        return self._convert_observation(obs, obs)

    def step(
        self, action: np.ndarray
    ) -> Tuple[Dict[str, np.ndarray], float, bool, Dict[str, Any]]:
        """One environment step with sparse reward matching DEX/SurRoL."""
        result = self.metaworld_env.step(action)
        if len(result) == 5:
            obs, reward_dense, terminated, truncated, info = result
            done = terminated or truncated
        else:
            obs, reward_dense, done, info = result

        self._episode_length += 1
        if not isinstance(info, dict):
            info = {}

        is_success = False
        if "success" in info:
            is_success = bool(info["success"])
        elif "is_success" in info:
            is_success = bool(info["is_success"])
        info["is_success"] = is_success
        self._last_info = info

        # Truncate episode at 50 steps (override MetaWorld's longer episodes)
        if self._episode_length >= self._max_episode_steps:
            done = True
            if "TimeLimit.truncated" not in info:
                info["TimeLimit.truncated"] = True

        # Convert dense Meta-World rewards to sparse DEX-style rewards:
        # success -> 0, failure -> -1
        reward = 0.0 if is_success else -1.0

        obs_dict = self._convert_observation(obs, obs)
        return obs_dict, reward, done, info

    def _convert_observation(
        self, obs: np.ndarray, goal: Optional[np.ndarray] = None
    ) -> Dict[str, np.ndarray]:
        if goal is None:
            goal = obs

        obs = np.array(obs, dtype=np.float32)
        goal = np.array(goal, dtype=np.float32)

        return {
            "observation": obs,
            "achieved_goal": obs,
            "desired_goal": goal,
        }

    def compute_reward(self, achieved_goal, desired_goal, info=None):
        """
        Goal-conditioned reward for HER:
        0 if goal achieved, -1 otherwise (sparse, DEX-style).
        """
        achieved_goal = np.array(achieved_goal, dtype=np.float32)
        desired_goal = np.array(desired_goal, dtype=np.float32)

        if achieved_goal.ndim == 1:
            distance = np.linalg.norm(achieved_goal - desired_goal)
        else:
            distance = np.linalg.norm(achieved_goal - desired_goal, axis=-1)

        threshold = 0.05
        if hasattr(self.metaworld_env, "success_threshold"):
            threshold = self.metaworld_env.success_threshold
        elif hasattr(self.metaworld_env, "unwrapped") and hasattr(
            self.metaworld_env.unwrapped, "success_threshold"
        ):
            threshold = self.metaworld_env.unwrapped.success_threshold

        reward = -(distance > threshold).astype(np.float32)
        if achieved_goal.ndim == 1:
            return float(reward)
        return reward

    def render(self, mode: str = "human", **kwargs):
        if hasattr(self.metaworld_env, "render_mode"):
            original_mode = self.metaworld_env.render_mode
            self.metaworld_env.render_mode = mode
            try:
                return self.metaworld_env.render()
            finally:
                self.metaworld_env.render_mode = original_mode
        try:
            return self.metaworld_env.render(mode=mode, **kwargs)
        except TypeError:
            return self.metaworld_env.render()

    def close(self):
        return self.metaworld_env.close()

    @property
    def unwrapped(self):
        return self.metaworld_env


def create_metaworld_env(task_name: str, seed: Optional[int] = None) -> MetaWorldAdapter:
    """
    Create a Meta-World environment wrapped in MetaWorldAdapter.

    Args:
        task_name: 'MT10', 'MT50', or a specific v3 task name key.
        seed: Optional random seed.
    """
    try:
        import metaworld

        try:
            from metaworld import MT10, MT50
        except ImportError:
            try:
                from metaworld.benchmarks import MT10, MT50
            except ImportError:
                MT10 = getattr(metaworld, "MT10", None)
                MT50 = getattr(metaworld, "MT50", None)
                if MT10 is None:
                    raise ImportError("Could not find MT10/MT50 in metaworld package")

        # Benchmarks
        if "mt10" in task_name.lower() or task_name.lower() == "mt10":
            ml10 = MT10(seed=seed if seed is not None else 1)
            task = ml10.train_tasks[0]
            env_name = task.env_name
        elif "mt50" in task_name.lower() or task_name.lower() == "mt50":
            ml50 = MT50(seed=seed if seed is not None else 1)
            task = ml50.train_tasks[0]
            env_name = task.env_name
        else:
            env_name = task_name

        # v3 goal-observable API
        if not env_name.endswith("-goal-observable"):
            env_key = f"{env_name}-goal-observable"
        else:
            env_key = env_name

        if hasattr(metaworld, "ALL_V3_ENVIRONMENTS_GOAL_OBSERVABLE"):
            env_cls = metaworld.ALL_V3_ENVIRONMENTS_GOAL_OBSERVABLE.get(env_key)
            if env_cls is None:
                raise ValueError(
                    f"Environment {env_key} not found in ALL_V3_ENVIRONMENTS_GOAL_OBSERVABLE"
                )
            env = env_cls()
        else:
            raise ImportError("Meta-World 3.0 API not available (missing v3 env dict)")

        if seed is not None and hasattr(env, "seed"):
            env.seed(seed)

        return MetaWorldAdapter(env)
    except ImportError as e:
        raise ImportError(
            "Meta-World is not installed. Install it with: pip install metaworld"
        ) from e


