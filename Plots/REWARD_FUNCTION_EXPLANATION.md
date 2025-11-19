# Reward Function Explanation

## Overview

The DEX framework uses a **sparse reward function** for goal-conditioned reinforcement learning tasks. The reward is binary: either success (0) or failure (-1) based on whether the achieved goal is within a distance threshold of the desired goal.

---

## Reward Function Formula

### General Formula (Sparse Reward)

```python
def compute_reward(self, achieved_goal, desired_goal, info):
    """
    Sparse reward function.
    Returns: 0 if success, -1 if failure
    """
    return self._is_success(achieved_goal, desired_goal).astype(np.float32) - 1.0
```

### Success Criteria

```python
def _is_success(self, achieved_goal, desired_goal):
    """
    Check if achieved goal is within distance threshold of desired goal.
    """
    d = goal_distance(achieved_goal, desired_goal)  # Euclidean distance
    return (d < self.distance_threshold).astype(np.float32)
```

### Distance Calculation

```python
def goal_distance(goal_a, goal_b):
    """
    Compute Euclidean distance between two goal positions.
    """
    return np.linalg.norm(goal_a - goal_b, axis=-1)
```

---

## Reward Values

### Standard Tasks (NeedlePick, GauzeRetrieve, etc.)

**Reward Structure:**
- **Success**: `reward = 0.0` (when distance < threshold)
- **Failure**: `reward = -1.0` (when distance >= threshold)

**Mathematical Expression:**
```
reward = is_success(achieved_goal, desired_goal) - 1.0

where:
  is_success = 1.0 if ||achieved_goal - desired_goal|| < distance_threshold
  is_success = 0.0 otherwise
```

**Distance Threshold:**
- Base threshold: `DISTANCE_THRESHOLD = 0.005` meters (5mm)
- Scaled threshold: `distance_threshold = 0.005 * SCALING`
- For NeedlePick/GauzeRetrieve: `SCALING = 5.0` → threshold = `0.025` meters (25mm)

---

## Task-Specific Reward Functions

### 1. NeedlePick-v0

```python
# Inherits from PsmEnv
def compute_reward(self, achieved_goal, desired_goal, info):
    return self._is_success(achieved_goal, desired_goal).astype(np.float32) - 1.0

def _is_success(self, achieved_goal, desired_goal):
    d = goal_distance(achieved_goal, desired_goal)
    return (d < self.distance_threshold).astype(np.float32)
```

**Success Criteria:**
- Needle position must be within 25mm (0.025m) of goal position
- 3D Euclidean distance: `sqrt((x-x')² + (y-y')² + (z-z')²) < 0.025`

**Reward:**
- Success: `0.0`
- Failure: `-1.0`

---

### 2. PegTransfer-v0

```python
def _is_success(self, achieved_goal, desired_goal):
    """
    More strict success criteria:
    - XY position within threshold
    - Z position (height) within threshold
    """
    return np.logical_and(
        goal_distance(achieved_goal[..., :2], desired_goal[..., :2]) < 5e-3 * self.SCALING,  # XY: 25mm
        np.abs(achieved_goal[..., -1] - desired_goal[..., -1]) < 4e-3 * self.SCALING  # Z: 20mm
    ).astype(np.float32)
```

**Success Criteria:**
- XY distance: `< 0.025m` (25mm)
- Z distance: `< 0.020m` (20mm)
- Both conditions must be satisfied

**Reward:**
- Success: `0.0`
- Failure: `-1.0`

---

### 3. GauzeRetrieve-v0

```python
# Inherits from PsmEnv (same as NeedlePick)
def compute_reward(self, achieved_goal, desired_goal, info):
    return self._is_success(achieved_goal, desired_goal).astype(np.float32) - 1.0
```

**Success Criteria:**
- Gauze position within 25mm of goal position
- 3D Euclidean distance check

**Reward:**
- Success: `0.0`
- Failure: `-1.0`

---

## Reward Scaling in Agent

### Reward Scale Parameter

The agent configuration includes a `reward_scale` parameter:

```yaml
reward_scale: 1  # Default: no scaling
```

**Usage in Critic Update:**
```python
target_Q = self.reward_scale * reward + (self.discount * target_V).detach()
```

**Effect:**
- `reward_scale = 1`: No scaling (rewards remain -1.0 or 0.0)
- `reward_scale > 1`: Amplifies rewards (e.g., -2.0 or 0.0)
- `reward_scale < 1`: Reduces rewards (e.g., -0.5 or 0.0)

---

## Why Sparse Rewards?

### Advantages:
1. **Clear Success Signal**: Binary reward provides unambiguous success/failure signal
2. **Goal-Conditioned Learning**: Works well with HER (Hindsight Experience Replay)
3. **Task-Agnostic**: Same reward structure across different tasks
4. **Simplicity**: Easy to understand and implement

### Challenges:
1. **Sparse Signal**: Agent only receives reward at task completion
2. **Exploration Difficulty**: Hard to learn without intermediate rewards
3. **Sample Efficiency**: Requires many samples to learn

### Solutions in DEX:
1. **HER (Hindsight Experience Replay)**: Relabels failed episodes with achieved goals as desired goals
2. **Demonstration Guidance**: Uses expert demonstrations to guide exploration
3. **Uncertainty Exploration**: BlackDROPS adds exploration bonus to Q-values
4. **Physics Guidance**: WhiteBox ensures feasible actions

---

## Reward in Training Loop

### Step Function Flow:

```python
# In environment step()
obs, reward, done, info = env.step(action)

# Reward computation:
reward = env.compute_reward(
    obs['achieved_goal'],  # Current object/end-effector position
    obs['desired_goal'],   # Target position
    info                   # Contains is_success flag
)
```

### Storage in Replay Buffer:

```python
# In sampler
episode.append(AttrDict(
    reward=reward,        # -1.0 or 0.0
    success=info['is_success'],  # True or False
    info=info
))
```

### Usage in Critic Update:

```python
# In agent.update_critic()
target_Q = self.reward_scale * reward + (self.discount * target_V).detach()
```

**Example:**
- If `reward = -1.0`, `reward_scale = 1`, `discount = 0.99`:
  - `target_Q = -1.0 + 0.99 * V(next_state)`
  - Typically ranges from `-1.0` to `-0.01` (if V ≈ 0)

---

## Episode Reward Calculation

### Total Episode Reward:

The **episode reward** (stored in CSV files) is the **sum of all step rewards** in an episode:

```python
episode_reward = sum(rewards_for_all_steps_in_episode)
```

**Example for 50-step episode:**
- If task succeeds at step 50:
  - Steps 1-49: `reward = -1.0` each
  - Step 50: `reward = 0.0` (success)
  - **Episode reward = 49 × (-1.0) + 0.0 = -49.0**

- If task fails:
  - All 50 steps: `reward = -1.0` each
  - **Episode reward = 50 × (-1.0) = -50.0**

**Why Negative?**
- Each step without success gives `-1.0` penalty
- Success gives `0.0` (no penalty, but no bonus either)
- Better performance = less negative (closer to 0)
- Perfect performance = `0.0` (succeeds immediately)

---

## Comparison with Dense Rewards

### Dense Reward Example (EcmActiveTrack):

```python
def compute_reward(self, achieved_goal, desired_goal, info):
    """Dense reward - provides continuous feedback."""
    centroid, wz = achieved_goal[-3:-1], achieved_goal[-1]
    d = goal_distance(centroid, desired_goal) / 2
    reward = 1 - (d + np.linalg.norm(wz) * 0.1)
    return reward  # Range: [negative, 1.0]
```

**Differences:**
- **Sparse**: Binary (0 or -1), only at task completion
- **Dense**: Continuous (varies with distance), every step

**DEX uses sparse rewards** for most tasks to maintain consistency and leverage HER effectively.

---

## Summary

### Key Points:

1. **Reward Type**: Sparse (binary: 0 or -1)
2. **Success Condition**: Achieved goal within distance threshold of desired goal
3. **Distance Threshold**: 0.025m (25mm) for most tasks
4. **Reward Values**:
   - Success: `0.0`
   - Failure: `-1.0` per step
5. **Episode Reward**: Sum of all step rewards (typically negative, closer to 0 is better)
6. **Reward Scale**: Can be adjusted via `reward_scale` parameter (default: 1)
7. **HER Integration**: Sparse rewards work well with Hindsight Experience Replay

### Why This Design Works:

- **HER Compatibility**: Sparse rewards enable effective goal relabeling
- **Clear Signal**: Binary success/failure is unambiguous
- **Task Generalization**: Same structure across different surgical tasks
- **Combined with Guidance**: DEX uses demonstrations and uncertainty to overcome sparsity

