# Fine-Tuning Optimization for 85%+ Mean SR

## Current Performance
- **Mean SR**: 70.00%
- **Max SR**: 95.00%
- **Target**: 85%+ Mean SR, 100% Max SR

## Issues Identified
1. **High Variance**: Std = 32.49% (inconsistent performance)
2. **Training vs Evaluation Gap**: Training 90% vs Evaluation 70% (overfitting or variance)
3. **Max SR**: 95% (not reaching 100%)

## Optimization Changes Applied

### 1. Extended Phase Boundaries
- **Phase 1**: 750 → **1000 episodes** (more learning before refinement)
- **Phase 2**: 1500 → **1800 episodes** (more refinement time)
- **Reason**: Allow more learning in Phase 1, more refinement in Phase 2

### 2. Reduced Physics Interference
- **Physics Weight**: 0.05 → **0.03** (less interference)
- **Physics Anneal**: 750-1500 → **1000-1800** (aligned with phases)
- **Reason**: Less interference = better learning

### 3. More Lenient Constraints
- **Constraint Penalty**: 0.01 → **0.005** (50% reduction)
- **Workspace Penalty**: 0.1 → **0.05** (50% reduction)
- **Collision Penalty**: 0.2 → **0.1** (50% reduction)
- **Violation Threshold**: 0.03m → **0.05m** (more lenient)
- **Max Step Size**: 0.2m → **0.25m** (more flexibility)
- **Reason**: Allow more natural learning, only correct severe violations

### 4. Improved Learning Stability
- **Actor LR**: 7e-4 → **6e-4** (slightly reduced for stability)
- **Critic LR**: 1e-3 → **9e-4** (slightly reduced for stability)
- **Target Tau**: 0.005 → **0.004** (slower target updates)
- **Update Epoch**: 50 → **60** (more updates per episode)
- **Reason**: More stable learning, better convergence

### 5. Balanced Uncertainty Schedule
- **Uncertainty Anneal Start**: 10000 → **12000** (balanced)
- **Uncertainty Anneal End**: 25000 → **30000** (match baseline)
- **Reason**: More consistent with baseline, better exploration-exploitation balance

## Expected Improvements

**Before:**
- Mean SR: 70.00%
- Max SR: 95.00%
- Std: 32.49%

**After (Expected):**
- Mean SR: **85%+**
- Max SR: **100%**
- Std: **< 20%**

## Training Command

```bash
cd "/Users/hemanatharumugam/Documents/Avatar creation/DEX/DEX"
conda activate dex

# Train with optimized configuration (2000 episodes)
python whitebox/train_dex_blackdrops_whitebox.py \
    agent=dex_blackdrops_whitebox \
    task=NeedlePick-v0 \
    num_demo=100 \
    n_train_steps=100001 \
    use_wb=false \
    seed=4
```

## Key Optimizations Summary

| Parameter | Before | After | Impact |
|-----------|--------|-------|--------|
| Phase 1 End | 750 | 1000 | More learning |
| Phase 2 End | 1500 | 1800 | More refinement |
| Physics Weight | 0.05 | 0.03 | Less interference |
| Constraint Penalties | 0.01/0.1/0.2 | 0.005/0.05/0.1 | More lenient |
| Violation Threshold | 0.03m | 0.05m | More lenient |
| Actor LR | 7e-4 | 6e-4 | More stable |
| Update Epoch | 50 | 60 | More updates |

