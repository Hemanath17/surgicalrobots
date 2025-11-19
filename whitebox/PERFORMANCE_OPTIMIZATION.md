# Performance Optimization for Faster Initial Learning

## Problem Analysis

**Current Performance (Seed 5):**
- **Mean SR: 61.50%** (Target: 80%+)
- **Max SR: 100.00%**
- **Early Stage (0-500): Mean SR = 15.00%** ⚠️ VERY POOR
- **Mid Stage (500-1000): Mean SR = 56.67%**
- **Late Stage (1000+): Mean SR = 83.00%**

**Root Cause:**
- Very poor initial learning (15% Mean SR in early stage)
- WhiteBox activated too early (episode 500) - interfering with learning
- Insufficient exploration in early stages
- Learning rates too conservative
- Update frequency too low

## Optimizations Applied

### 1. Increased Learning Rates (Faster Initial Learning)
- **Actor LR**: 6e-4 → **8e-4** (+33%)
- **Critic LR**: 9e-4 → **1.2e-3** (+33%)
- **Noise Eps**: 0.1 → **0.15** (+50% exploration)

### 2. Increased Update Frequency
- **Update Epoch**: 60 → **80** (+33% more updates per episode)
- **Soft Target Tau**: 0.004 → **0.005** (faster target network updates)

### 3. More Aggressive Exploration
- **Uncertainty Max Weight**: 0.15 → **0.20** (+33%)
- **Uncertainty Anneal**: 12000-30000 → **15000-35000** updates (longer exploration)

### 4. Delayed WhiteBox Activation
- **Phase 1 End**: 500 → **800 episodes** (300 more episodes of pure learning)
- **Phase 2 End**: 1200 → **1400 episodes** (extended refinement)
- **Physics Weight**: 0.04 → **0.03** (less interference)

### 5. More Lenient Physics Constraints
- **Constraint Penalty**: 0.008 → **0.005** (-37.5%)
- **Workspace Penalty**: 0.08 → **0.05** (-37.5%)
- **Collision Penalty**: 0.15 → **0.10** (-33.3%)
- **Max Step Size**: 0.22 → **0.25** (+13.6%)
- **Violation Threshold**: 0.04m → **0.05m** (+25%)

## New Phase Schedule

### Phase 1: Episodes 0-800
- **DEX + BlackDROPS only**
- WhiteBox: **DISABLED**
- Uncertainty: **ENABLED** (aggressive exploration)
- **Goal**: Learn basic policy quickly with high exploration

### Phase 2: Episodes 800-1400
- **DEX + BlackDROPS + WhiteBox**
- WhiteBox: **ENABLED** (physics guidance)
- Uncertainty: **DISABLED** (no exploration)
- **Goal**: Refine policy with physics (600 episodes)

### Phase 3: Episodes 1400+
- **DEX + BlackDROPS + WhiteBox**
- WhiteBox: **ENABLED**
- Uncertainty: **DISABLED**
- **Goal**: Fine-tune and stabilize

## Expected Performance Improvements

### Early Stage (0-500 episodes)
- **Before**: 15.00% Mean SR
- **Expected**: 40-50% Mean SR
- **Improvement**: +25-35% (2-3x better)

### Overall Performance
- **Before**: 61.50% Mean SR
- **Target**: 80%+ Mean SR
- **Improvement**: +18.5%+

## Training Command

```bash
cd "/Users/hemanatharumugam/Documents/Avatar creation/DEX/DEX"
conda activate dex

# Train with optimized configuration
python whitebox/train_dex_blackdrops_whitebox.py \
    agent=dex_blackdrops_whitebox \
    task=NeedlePick-v0 \
    num_demo=100 \
    n_train_steps=100001 \
    use_wb=false \
    seed=6
```

## Key Principles

1. **Let the agent learn first** - Delay WhiteBox until episode 800
2. **Aggressive exploration early** - Higher uncertainty weight, longer exploration period
3. **Faster learning** - Higher learning rates, more updates per episode
4. **Minimal interference** - Lenient physics constraints, lower physics weight
5. **Gradual refinement** - Add physics guidance after basic policy is learned

## Monitoring

After training, check:
- Early stage performance (episodes 0-500) - should be 40-50%+
- Overall Mean SR - should be 80%+
- Learning curve smoothness - should show steady improvement
- No regressions - should maintain or improve performance

