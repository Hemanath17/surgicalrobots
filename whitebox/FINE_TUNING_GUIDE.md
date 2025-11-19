# Fine-Tuning Guide: Improving Mean Performance to 80%+

## Problem Analysis

**Current Performance:**
- Mean Success Rate: 50.5%
- Standard Deviation: 33.3% (high variance)
- Episodes >= 80%: Only 5/20 (25%)
- Issue: Inconsistent performance (sometimes 100%, sometimes 0%)

## Fine-Tuning Changes Applied

### 1. Learning Rate Adjustments (Stability)
- **Actor LR**: 7e-4 → 5e-4 (reduced for stability)
- **Critic LR**: 1e-3 → 8e-4 (reduced for stability)
- **Target Tau**: 0.005 → 0.003 (slower target updates)

### 2. Training Frequency (Consistency)
- **Update Epoch**: 50 → 75 (more updates per episode)
- More frequent updates = smoother, more consistent learning

### 3. Uncertainty Exploration (Balance)
- **Max Weight**: 0.15 → 0.12 (slightly reduced)
- **Anneal Start**: 15000 → 10000 (earlier transition)
- **Anneal End**: 30000 → 25000 (more exploitation time)

### 4. WhiteBox Physics (Minimal Interference)
- **Physics Weight**: 0.05 → 0.03 (further reduced)
- **Adaptive Weight**: Enabled (reduces as performance improves)
- **Violation Threshold**: 0.01m → 0.02m (only correct extreme violations)
- **Max Step Size**: 0.15m → 0.2m (more flexibility)

### 5. Constraint Penalties (Lenient)
- **Constraint Penalty**: 0.01 → 0.005
- **Workspace Penalty**: 0.1 → 0.05
- **Collision Penalty**: 0.2 → 0.1

## Training Strategy

### Option 1: Continue Training (Recommended)
Continue training from checkpoint to allow more convergence:

```bash
# Continue from latest checkpoint
python whitebox/train_dex_blackdrops_whitebox.py \
    agent=dex_blackdrops_whitebox \
    task=NeedlePick-v0 \
    num_demo=100 \
    n_train_steps=200000  # Train for 4000 episodes
```

### Option 2: Fresh Training with Fine-Tuned Config
Start fresh with optimized hyperparameters:

```bash
# Fresh training with fine-tuned config
python whitebox/train_dex_blackdrops_whitebox.py \
    agent=dex_blackdrops_whitebox \
    task=NeedlePick-v0 \
    num_demo=100 \
    n_train_steps=200000
```

### Option 3: Resume from Best Checkpoint
Resume from the checkpoint with best performance:

```bash
# Resume from best checkpoint (episode 2000)
python whitebox/train_dex_blackdrops_whitebox.py \
    agent=dex_blackdrops_whitebox \
    task=NeedlePick-v0 \
    num_demo=100 \
    n_train_steps=200000 \
    # Add checkpoint loading if supported
```

## Expected Improvements

With these fine-tuning changes:

1. **Reduced Variance**: Lower learning rates + more updates = more stable learning
2. **Better Consistency**: Adaptive physics weight reduces interference as agent improves
3. **Faster Convergence**: Earlier uncertainty annealing = more exploitation time
4. **Higher Mean SR**: Expected to reach 70-80%+ mean success rate

## Monitoring

Watch for:
- **Mean SR**: Should increase to 80%+
- **Variance**: Should decrease (std < 20%)
- **Consistency**: More episodes >= 80% (target: 80%+ of episodes)

## Additional Fine-Tuning Options

If mean SR still < 80% after 4000 episodes:

1. **Further reduce learning rates**:
   ```yaml
   actor_lr: 3e-4
   critic_lr: 5e-4
   ```

2. **Increase training episodes**:
   ```yaml
   n_train_steps: 300000  # 6000 episodes
   ```

3. **Disable WhiteBox physics** (if still interfering):
   ```yaml
   whitebox:
     enabled: false
   ```

4. **Increase update frequency**:
   ```yaml
   update_epoch: 100
   ```

## Performance Targets

- **Mean SR**: 80%+ (current: 50.5%)
- **Std Dev**: < 20% (current: 33.3%)
- **Episodes >= 80%**: 80%+ (current: 25%)
- **Max SR**: Maintain 100% (current: 100%)

