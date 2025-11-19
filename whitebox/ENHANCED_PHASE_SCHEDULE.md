# Enhanced Phase Schedule for 85%+ Mean SR

## New Phase Boundaries

### Phase 1: Episodes 0-500
- **DEX + BlackDROPS only**
- WhiteBox: **DISABLED**
- Uncertainty: **ENABLED** (exploration)
- **Goal**: Learn basic policy quickly

### Phase 2: Episodes 500-1200
- **DEX + BlackDROPS + WhiteBox**
- WhiteBox: **ENABLED** (physics guidance)
- Uncertainty: **DISABLED** (no exploration)
- **Goal**: Refine policy with physics (700 episodes of refinement)

### Phase 3: Episodes 1200+
- **DEX + BlackDROPS + WhiteBox**
- WhiteBox: **ENABLED**
- Uncertainty: **DISABLED**
- **Goal**: Fine-tune and stabilize (800+ episodes)

## Key Improvements

1. **Earlier WhiteBox Start**: Episode 500 (vs 750)
   - Physics guidance starts earlier
   - More time for refinement

2. **Extended Phase 2**: 700 episodes (500-1200)
   - More refinement time
   - Better policy quality

3. **Extended Phase 3**: 800+ episodes (1200+)
   - More fine-tuning time
   - Higher consistency

## Configuration

- **Physics Weight**: 0.04 (good guidance)
- **Physics Anneal**: 500-1200 (aligned with phases)
- **Constraint Penalties**: Balanced (0.008/0.08/0.15)
- **Violation Threshold**: 0.04m
- **Learning Rates**: Stable (6e-4/9e-4)
- **Update Epoch**: 60

## Expected Performance

- **Mean SR**: 85%+ (target)
- **Max SR**: 100% (maintain)
- **Variance**: < 20% (reduced)

## Training Command

```bash
cd "/Users/hemanatharumugam/Documents/Avatar creation/DEX/DEX"
conda activate dex

# Train with enhanced phase schedule
python whitebox/train_dex_blackdrops_whitebox.py \
    agent=dex_blackdrops_whitebox \
    task=NeedlePick-v0 \
    num_demo=100 \
    n_train_steps=100001 \
    use_wb=false \
    seed=5
```

