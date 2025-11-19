# Training Process Explanation: Red Mark, Goals, and Learning

This document explains:
- **What is the red mark?** - The goal visualization
- **How does the robot know where the red mark is?** - Goal representation in observations
- **How does training work?** - The goal-conditioned reinforcement learning process
- **What counts as success?** - Success criteria and reward calculation

---

## 1. What is the Red Mark?

### Visual Representation
The **red mark** you see in the visualization is a **red sphere** that represents the **desired goal position** for the task.

### Implementation
The red sphere is created during environment setup:

```122:124:SurRoL/surrol/tasks/psm_env.py
# for goal plotting
obj_id = p.loadURDF(os.path.join(ASSET_DIR_PATH, 'sphere/sphere.urdf'),
                    globalScaling=self.SCALING)
self.obj_ids['fixed'].append(obj_id)  # 0
```

The sphere is positioned at the goal location at the start of each episode:

```283:286:SurRoL/surrol/tasks/psm_env.py
def _sample_goal_callback(self):
    """ Set the red sphere pose for goal visualization
    """
    p.resetBasePositionAndOrientation(self.obj_ids['fixed'][0], self.goal, (0, 0, 0, 1))
```

### Purpose
- **Visual Aid**: Helps humans understand where the robot needs to reach
- **Debugging**: Allows visualization of goal positions during training
- **Demonstration**: Shows the target location for data generation

**Important**: The red sphere is **only for visualization**. The robot doesn't "see" it - it receives the goal position as numerical data in the observation.

---

## 2. How Does the Robot Know Where the Red Mark Is?

### Goal Representation in Observations
The robot receives the goal position through the **observation dictionary** that contains three key components:

```174:178:SurRoL/surrol/tasks/psm_env.py
obs = {
    'observation': observation.copy(),
    'achieved_goal': achieved_goal.copy(),
    'desired_goal': self.goal.copy()
}
return obs
```

### Observation Components

1. **`'observation'`**: Current state of the robot and environment
   - Robot end-effector position and orientation
   - Object position (if applicable)
   - Relative positions
   - Waypoint information

2. **`'achieved_goal'`**: Current position of the object/end-effector
   - For NeedlePick: Position of the needle (or waypoint on needle)
   - This is what the robot has currently achieved

3. **`'desired_goal'`**: Target position (where the red mark is)
   - This is the goal position sampled at episode start
   - **This is how the robot "knows" where the red mark is**

### Goal Sampling
At the start of each episode, a new goal is sampled:

```59:66:SurRoL/surrol/tasks/needle_pick.py
def _sample_goal(self) -> np.ndarray:
    """ Samples a new goal and returns it.
    """
    workspace_limits = self.workspace_limits1
    goal = np.array([workspace_limits[0].mean() + 0.01 * np.random.randn() * self.SCALING,
                     workspace_limits[1].mean() + 0.01 * np.random.randn() * self.SCALING,
                     workspace_limits[2][1] - 0.04 * self.SCALING])
    return goal.copy()
```

The goal is a **3D position** `[x, y, z]` in the workspace.

### How the Agent Uses the Goal
The agent receives the observation dictionary and processes it:

1. **State Preprocessing**: The agent concatenates `observation` and `desired_goal`:
   ```python
   # From dex/agents/base.py
   inputs = np.concatenate([obs_norm, g_norm], axis=1)
   ```

2. **Policy Network**: The actor network takes this combined input and outputs an action
   - Input: `[robot_state, object_state, desired_goal]`
   - Output: `[dx, dy, dz, dyaw, gripper_action]`

3. **Goal-Conditioned Learning**: The agent learns to map `(state, goal) → action`
   - The same policy can work for different goals
   - The goal is part of the input, not learned separately

---

## 3. How Does Training Actually Happen?

### Training Loop Overview

The training process follows this cycle:

```
1. Reset Environment → Sample New Goal → Position Red Sphere
2. Collect Episode:
   - Get observation (includes desired_goal)
   - Agent selects action based on (state, goal)
   - Execute action in environment
   - Receive reward and next observation
   - Store transition in replay buffer
3. Update Agent:
   - Sample batch from replay buffer
   - Compute loss (actor + critic)
   - Update neural networks
4. Evaluate periodically
5. Repeat
```

### Step-by-Step Training Process

#### Step 1: Episode Initialization
```python
# Environment reset (SurRoL/surrol/gym/surrol_env.py)
obs = env.reset()
# Inside reset():
self.goal = self._sample_goal().copy()  # Sample new goal
self._sample_goal_callback()  # Position red sphere at goal
obs = self._get_obs()  # Return observation with desired_goal
```

#### Step 2: Action Selection
```python
# Agent gets action (dex/modules/samplers.py)
action = self._agent.get_action(obs, noise=is_train)
# The agent:
# 1. Extracts 'observation' and 'desired_goal' from obs dict
# 2. Normalizes both
# 3. Concatenates: [normalized_obs, normalized_goal]
# 4. Passes through actor network → action
```

#### Step 3: Environment Step
```python
# Execute action (SurRoL/surrol/gym/surrol_env.py)
obs, reward, done, info = env.step(action)
# Inside step():
# 1. Apply action to robot
# 2. Step physics simulation
# 3. Get new observation
# 4. Compute reward: reward = is_success(achieved_goal, desired_goal) - 1.0
# 5. Check success: distance(achieved_goal, desired_goal) < threshold
```

#### Step 4: Store Experience
```python
# Store in replay buffer (dex/trainers/rl_trainer.py)
self.buffer.store_episode(transitions_batch)
# Transitions include:
# - obs: current observation (with desired_goal)
# - action: action taken
# - reward: reward received
# - obs_next: next observation
# - done: episode termination flag
```

#### Step 5: Update Agent
```python
# Update policy (dex/trainers/rl_trainer.py)
metrics = self.agent.update(self.buffer, self.demo_buffer)
# The agent:
# 1. Samples batch from replay buffer
# 2. Applies HER (Hindsight Experience Replay) - may relabel goals
# 3. Computes critic loss (Q-value prediction)
# 4. Computes actor loss (policy improvement)
# 5. Updates neural networks via backpropagation
```

### Hindsight Experience Replay (HER)
A key component of goal-conditioned RL:

- **Problem**: Sparse rewards make learning slow
- **Solution**: HER relabels failed episodes with new goals
- **Example**: 
  - Episode: Robot tried to reach goal A, ended at position B
  - HER: Treat this as if goal was B (success!) and learn from it
  - Result: Learn from failures, not just successes

---

## 4. What Counts as Success?

### Success Criteria
Success is determined by checking if the **achieved goal** is within a **distance threshold** of the **desired goal**:

```229:233:SurRoL/surrol/tasks/psm_env.py
def _is_success(self, achieved_goal, desired_goal):
    """ Indicates whether or not the achieved goal successfully achieved the desired goal.
    """
    d = goal_distance(achieved_goal, desired_goal)
    return (d < self.distance_threshold).astype(np.float32)
```

### Distance Threshold
- **Base threshold**: `0.005` meters (5mm)
- **Scaled threshold**: `0.005 * SCALING`
- **For NeedlePick**: `SCALING = 5.0` → threshold = `0.025` meters (25mm)

### Success Check
The success check happens at **every step** during the episode:

```111:114:SurRoL/surrol/gym/surrol_env.py
info = {
    'is_success': self._is_success(obs['achieved_goal'], self.goal),
} if isinstance(obs, dict) else {'achieved_goal': None}
```

### Reward Calculation
The reward is **sparse** (binary):

```84:90:SurRoL/surrol/tasks/psm_env.py
def compute_reward(self, achieved_goal: np.ndarray, desired_goal: np.ndarray, info):
    """ All sparse reward.
    The reward is 0 or -1.
    """
    # d = goal_distance(achieved_goal, desired_goal)
    # return - (d > self.distance_threshold).astype(np.float32)
    return self._is_success(achieved_goal, desired_goal).astype(np.float32) - 1.
```

- **Success** (distance < threshold): `reward = 1.0 - 1.0 = 0.0`
- **Failure** (distance >= threshold): `reward = 0.0 - 1.0 = -1.0`

### Episode Success
An episode is considered successful if the **final step** achieves the goal:

```101:101:dex/utils/rl_utils.py
avg_success_rate=rollout.success[-1]
```

The `rollout.success[-1]` takes the success flag from the **last step** of the episode.

---

## 5. Example: NeedlePick Task

### Task Goal
Move the needle to the target position (red mark).

### Goal Sampling (NeedlePick)
```python
# Goal is sampled in the workspace
goal = [x, y, z] where:
- x: workspace center + small random offset
- y: workspace center + small random offset  
- z: near top of workspace (workspace_limits[2][1] - 0.04 * SCALING)
```

### Achieved Goal (NeedlePick)
For NeedlePick, the achieved goal is the **waypoint position** on the needle:

```165:165:SurRoL/surrol/tasks/psm_env.py
achieved_goal = object_pos.copy() if not self._waypoint_goal else waypoint_pos.copy()
```

Since `_waypoint_goal = True` for NeedlePick, it uses `waypoint_pos` (a specific point on the needle).

### Success Condition
The needle's waypoint must be within **25mm** of the red mark position.

---

## Summary

| Concept | Explanation |
|---------|-------------|
| **Red Mark** | Visual representation (red sphere) of the desired goal position |
| **Goal Knowledge** | Robot receives goal as `desired_goal` in observation dictionary |
| **Training** | Goal-conditioned RL: agent learns `(state, goal) → action` mapping |
| **Success** | Achieved goal within distance threshold (5mm base, 25mm for NeedlePick) |
| **Reward** | Sparse: 0 if success, -1 if failure |

### Key Files
- **Goal Visualization**: `SurRoL/surrol/tasks/psm_env.py` (`_sample_goal_callback`)
- **Goal Sampling**: `SurRoL/surrol/tasks/needle_pick.py` (`_sample_goal`)
- **Observation**: `SurRoL/surrol/tasks/psm_env.py` (`_get_obs`)
- **Training Loop**: `dex/trainers/rl_trainer.py` (`_train_episode`)
- **Success Check**: `SurRoL/surrol/tasks/psm_env.py` (`_is_success`)

