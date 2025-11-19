# Training Metrics Explanation

This document explains key concepts used in the DEX training framework:
- **d100**: Number of demonstrations used
- **Success Rate**: How it's calculated
- **Rewards**: How they're computed

---

## 1. What is "d100"?

### Definition
**"d100"** refers to the number of **demonstrations** (expert trajectories) used for training. In this case, `d100` means **100 demonstration episodes**.

### Configuration
The number of demonstrations is specified in the training configuration:

```13:13:dex/configs/train.yaml
num_demo: 100
```

### Directory Structure
The `d100` notation appears in the experiment directory structure:

```
exp_local/
  └── <task>/
      └── <method>/
          └── d100/          # 100 demonstrations used
              └── s<seed>/   # Training seed
                  └── eval.csv
```

### How Demonstrations are Used

1. **Loading Demonstrations** (`dex/utils/rl_utils.py`):
   - Demonstrations are loaded from: `SurRoL/surrol/data/demo/`
   - File format: `data_<task>_random_<num_demo>.npz`
   - Example: `data_NeedlePick-v0_random_100.npz` (100 demos for NeedlePick)

2. **Initialization Process**:
   ```python
   # From dex/utils/rl_utils.py:init_buffer()
   demo_path = os.path.join(os.getcwd(),'SurRoL/surrol/data/demo')
   file_name = f"data_{cfg.task}_random_{cfg.num_demo}.npz"
   demo = np.load(demo_path, allow_pickle=True)
   demo_obs, demo_acs = demo['obs'], demo['acs']
   
   # Load all demonstration episodes into replay buffer
   for epsd in range(cfg.num_demo):
       # Store each demo episode in the buffer
       buffer.store_episode(episode)
   ```

3. **Purpose**:
   - **Pre-training**: Initialize the replay buffer with expert demonstrations
   - **Guided Learning**: DEX uses demonstrations to guide exploration
   - **Behavioral Cloning**: Provides initial policy behavior before RL training

### Why 100 Demonstrations?
- **Balance**: Enough data to provide good initialization without being excessive
- **Standard Practice**: Common in imitation learning and demonstration-guided RL
- **Task Complexity**: Sufficient for surgical tasks like NeedlePick, PegTransfer, GauzeRetrieve

---

## 2. How is Success Rate Calculated?

### Definition
**Success Rate (SR)** is the percentage of evaluation episodes where the agent successfully completes the task.

### Calculation Process

#### Step 1: Episode Success Flag
During each episode, the environment tracks whether the task was completed:

```36:36:dex/modules/samplers.py
success=info['is_success'],
```

The `info['is_success']` flag comes from the environment's `_is_success()` method, which checks if the achieved goal is within the distance threshold of the desired goal.

#### Step 2: Final Success Value
For each episode, the success rate is determined by the **final success flag** at the end of the episode:

```101:101:dex/utils/rl_utils.py
avg_success_rate=rollout.success[-1]
```

**Key Point**: `rollout.success[-1]` takes the **last value** in the success array, which indicates whether the episode ended successfully.

#### Step 3: Average Across Evaluation Episodes
During evaluation, multiple episodes are run (default: `n_eval_episodes: 20`):

```191:214:dex/trainers/rl_trainer.py
def eval(self):
    '''Eval agent.'''
    eval_rollout_storage = RolloutStorage()
    for _ in range(self.cfg.n_eval_episodes):
        episode, _, env_steps = self.eval_sampler.sample_episode(is_train=False, render=True)
        eval_rollout_storage.append(episode)
    rollout_status = eval_rollout_storage.rollout_stats()
    if self.use_multiple_workers:
        rollout_status = mpi_gather_experience_rollots(rollout_status)
        for key, value in rollout_status.items():
            rollout_status[key] = value.mean()

    if self.is_chef:
        if self.cfg.use_wb:
            self.wb.log_outputs(rollout_status, eval_rollout_storage, log_images=True, step=self.global_step)
        with self.logger.log_and_dump_ctx(self.global_step, ty='eval') as log:
            log('episode_sr', rollout_status.avg_success_rate)
            log('episode_reward', rollout_status.avg_reward)
            log('episode_length', env_steps)
            log('episode', self.global_episode)
            log('step', self.global_step)

    del eval_rollout_storage
    return rollout_status.avg_success_rate
```

The `RolloutStorage.rollout_stats()` method computes the average:

```94:103:dex/utils/rl_utils.py
def rollout_stats(self):
    """Returns AttrDict of average statistics over the rollouts."""
    assert self.rollouts    # rollout storage should not be empty
    stats = RecursiveAverageMeter()
    for rollout in self.rollouts:
        stats.update(AttrDict(
            avg_reward=np.stack(rollout.reward).sum(),
            avg_success_rate=rollout.success[-1]
        ))
    return stats.avg
```

### Success Rate Formula

```
Success Rate = (Number of Successful Episodes) / (Total Evaluation Episodes)

Where:
- Successful Episode = episode where success[-1] == 1 (or True)
- Total Episodes = n_eval_episodes (default: 20)
```

### Example
If during evaluation:
- 15 out of 20 episodes complete successfully
- Success Rate = 15/20 = 0.75 = **75%**

### Success Criteria
Success is determined by the environment's `_is_success()` method, which checks if the achieved goal is within a distance threshold:

```python
def _is_success(self, achieved_goal, desired_goal):
    """Check if goal is achieved."""
    d = goal_distance(achieved_goal, desired_goal)
    return (d < self.distance_threshold).astype(np.float32)
```

For PSM tasks, the default `distance_threshold` is **0.005 meters (5mm)**.

---

## 3. How are Rewards Calculated?

### Reward Function Type
The PSM tasks (NeedlePick, PegTransfer, GauzeRetrieve) use a **sparse reward** function.

### Sparse Reward Formula

```84:90:SurRoL/surrol/tasks/psm_env.py
def compute_reward(self, achieved_goal: np.ndarray, desired_goal: np.ndarray, info):
    """ All sparse reward.
    The reward is 0 or -1.
    """
    # d = goal_distance(achieved_goal, desired_goal)
    # return - (d > self.distance_threshold).astype(np.float32)
    return self._is_success(achieved_goal, desired_goal).astype(np.float32) - 1.
```

### Reward Values
- **Success**: `reward = 1.0 - 1.0 = 0.0` (when goal is achieved)
- **Failure**: `reward = 0.0 - 1.0 = -1.0` (when goal is not achieved)

### Episode Reward Calculation
The **episode reward** is the **sum of all step rewards** in an episode:

```100:100:dex/utils/rl_utils.py
avg_reward=np.stack(rollout.reward).sum(),
```

### Example Episode Reward
For a 50-step episode:
- If task succeeds at step 30:
  - Steps 1-29: -1.0 each = -29.0
  - Steps 30-50: 0.0 each = 0.0
  - **Total Episode Reward = -29.0**

- If task never succeeds:
  - All 50 steps: -1.0 each
  - **Total Episode Reward = -50.0**

### Why Sparse Rewards?
1. **Task Clarity**: Binary success/failure is clear and unambiguous
2. **Surgical Precision**: Surgical tasks require precise completion, not partial credit
3. **Challenge**: Sparse rewards make learning harder, requiring better exploration strategies (which DEX addresses with demonstrations)

### Reward vs Success Rate
- **Reward**: Cumulative sum of step rewards (can be negative, typically -50 to 0)
- **Success Rate**: Binary success/failure percentage (0% to 100%)
- **Relationship**: Higher success rate → less negative episode rewards (closer to 0)

---

## Summary

| Metric | Definition | Calculation | Range |
|--------|------------|-------------|-------|
| **d100** | Number of demonstrations | Configuration parameter `num_demo: 100` | Integer (typically 100) |
| **Success Rate** | Percentage of successful episodes | `(successful_episodes / total_episodes) * 100` | 0% to 100% |
| **Episode Reward** | Sum of step rewards | `sum(reward_per_step)` | Typically -50 to 0 (for 50-step episodes) |

### Key Files
- **Configuration**: `dex/configs/train.yaml` (num_demo, n_eval_episodes)
- **Reward Calculation**: `SurRoL/surrol/tasks/psm_env.py` (compute_reward)
- **Success Tracking**: `dex/modules/samplers.py` (episode collection)
- **Statistics**: `dex/utils/rl_utils.py` (RolloutStorage.rollout_stats)
- **Evaluation**: `dex/trainers/rl_trainer.py` (eval method)

