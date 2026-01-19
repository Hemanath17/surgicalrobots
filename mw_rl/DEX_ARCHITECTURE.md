# DEX Architecture and MetaWorld Integration

## RL Model Hierarchy

The DEX agent uses the following model hierarchy:

```
BaseAgent (Abstract Base Class)
    ↓
DDPG (Deep Deterministic Policy Gradient)
    ↓
DDPGBC (DDPG + Behavioral Cloning)
    ↓
DEX (DDPGBC + Demonstration-guided Exploration)
```

### 1. **Base RL Model: DDPG** (Deep Deterministic Policy Gradient)
- **Paper**: [Continuous Control with Deep Reinforcement Learning](https://arxiv.org/abs/1509.02971)
- **Type**: Actor-Critic, Off-policy, Model-free
- **Key Components**:
  - Deterministic Actor (policy network)
  - Critic (Q-value network)
  - Target networks (soft updates via `soft_target_tau`)
  - Experience replay buffer
  - Gaussian action noise for exploration

### 2. **DDPGBC** (DDPG + Behavioral Cloning)
- **Paper**: [Overcoming Exploration in Reinforcement Learning with Demonstrations](https://arxiv.org/abs/1709.10089)
- **Additions over DDPG**:
  - Behavioral Cloning loss on demonstration data
  - Q-filter: only apply BC loss when demo action has higher Q-value than policy action
  - Dual buffer system: replay_buffer (RL data) + demo_buffer (demonstration data)

### 3. **DEX** (Demonstration-guided EXploration)
- **Core Innovation**: Local weighted regression for demonstration-guided exploration
- **Additions over DDPGBC**:
  - `compute_propagated_actions()`: k-NN based action propagation from demonstrations
  - Exploration guidance bonus in critic target: `target_Q += aux_weight * act_dist`
  - Actor loss includes demo guidance: `actor_loss = -(Q_out + aux_weight * act_dist)`
  - Uses `next_action` from replay buffer for temporal action propagation

## DEX Core Principles (All Maintained in MetaWorld Integration)

### 1. **Base RL Algorithm: DDPG**
✅ **Maintained**: MetaWorld integration uses the exact same `DEX` agent class, which inherits from `DDPGBC` → `DDPG`

### 2. **Actor-Critic Architecture**
✅ **Maintained**: 
- Deterministic Actor: `DeterministicActor(obs_dim+goal_dim, action_dim, hidden_dim=256)`
- Critic: `Critic(obs_dim+goal_dim+action_dim, hidden_dim=256)`
- Target networks with soft updates (`soft_target_tau = 0.005`)

### 3. **Goal-Conditioned RL with HER**
✅ **Maintained**:
- Hindsight Experience Replay (HER) with `strategy: future`, `k: 4`
- Observation format: `{observation, achieved_goal, desired_goal}`
- MetaWorld adapter converts to this format

### 4. **Demonstration Guidance (Local Weighted Regression)**
✅ **Maintained** (when demos available):
- k-NN based action propagation (`k = 5`)
- Local weighted regression: `topk_actions = weighted_sum(demo_actions)`
- Exploration bonus: `aux_weight = 5`
- Distance metric: L2 norm with `p_dist = 2`

⚠️ **Note**: MetaWorld training uses `num_demo = 0` (no demonstrations), so demo guidance is inactive. The agent falls back to pure DDPG behavior, but the architecture remains identical.

### 5. **Normalization**
✅ **Maintained**:
- Observation normalizer: `Normalizer(size=obs_dim, clip_range=5, eps=0.01)`
- Goal normalizer: `Normalizer(size=goal_dim, clip_range=5, eps=0.01)`
- Observation clipping: `clip_obs = 200`

### 6. **Reward Handling**
✅ **Maintained**:
- Reward scale: `reward_scale = 1`
- Reward clipping: `target_Q = clamp(target_Q, -clip_return, 0)` where `clip_return = 5 / (1 - discount)`
- Sparse rewards: success = 0, failure = -1 (MetaWorld adapter converts dense → sparse)

### 7. **Training Hyperparameters**
✅ **Maintained** (from `dex/configs/agent/dex.yaml`):
- Discount factor: `discount = 0.99`
- Actor learning rate: `actor_lr = 1e-3`
- Critic learning rate: `critic_lr = 1e-3`
- Action noise: `noise_eps = 0.1`
- Update epochs per episode: `update_epoch = 40`
- Soft target update: `soft_target_tau = 0.005`
- Seed steps: `n_seed_steps = 1000`

### 8. **Network Architecture**
✅ **Maintained**:
- Hidden dimension: `hidden_dim = 256`
- Input: `[observation, goal]` for actor
- Input: `[observation, goal, action]` for critic
- Activation: ReLU (default in `DeterministicActor` and `Critic`)

### 9. **Experience Replay**
✅ **Maintained**:
- Buffer capacity: `replay_buffer_capacity = 100,000`
- Batch size: `batch_size = 128`
- HER sampling: `k = 4` future goals per transition

### 10. **Episode Structure**
✅ **Maintained**:
- Episode length: 50 steps (MetaWorld adapter enforces this)
- Sparse rewards: 0 on success, -1 on failure
- Goal-conditioned: each episode has a goal state

## MetaWorld Integration Details

### What's Different (Only Environment-Related):
1. **Environment**: MetaWorld tasks instead of SurRoL tasks
2. **No Demonstrations**: `num_demo = 0` (MetaWorld doesn't provide demos)
3. **Episode Length**: Capped at 50 steps (MetaWorld default is 500, adapter truncates)

### What's Identical:
- ✅ Same `DEX` agent class
- ✅ Same network architecture
- ✅ Same hyperparameters
- ✅ Same training loop (via `RLTrainer`)
- ✅ Same HER implementation
- ✅ Same normalization
- ✅ Same reward processing
- ✅ Same update logic (falls back to replay_buffer when demo_buffer is empty)

## Verification

The MetaWorld integration:
1. ✅ Uses `agent.name = "DEX"` (loads from `dex/configs/agent/dex.yaml`)
2. ✅ Uses `make_agent()` factory to create the exact same DEX agent
3. ✅ Inherits all DEX principles through the class hierarchy
4. ✅ Only difference: `num_demo = 0` (no demo guidance, but architecture unchanged)

## Conclusion

**The MetaWorld integration uses the exact same base model (DDPG) and maintains all DEX ground principles.** The only difference is the absence of demonstrations, which causes the demo guidance component to be inactive, but the agent architecture, hyperparameters, and training methodology remain identical to standard DEX.

