# Training Command with Fine-Tuned Configuration

## Quick Start

Train with the fine-tuned configuration to achieve 80%+ mean success rate:

```bash
cd "/Users/hemanatharumugam/Documents/Avatar creation/DEX/DEX"
conda activate dex

# Option 1: Continue training (recommended - builds on existing progress)
python whitebox/train_dex_blackdrops_whitebox.py \
    agent=dex_blackdrops_whitebox \
    task=NeedlePick-v0 \
    num_demo=100 \
    n_train_steps=200000 \
    use_wb=false

# Option 2: Fresh training with fine-tuned config
python whitebox/train_dex_blackdrops_whitebox.py \
    agent=dex_blackdrops_whitebox \
    task=NeedlePick-v0 \
    num_demo=100 \
    n_train_steps=200000 \
    use_wb=false \
    seed=2  # Use different seed for fresh run
```

## Fine-Tuning Changes Summary

### Hyperparameters Adjusted:
- **Learning Rates**: Reduced for stability (Actor: 5e-4, Critic: 8e-4)
- **Update Frequency**: Increased to 75 updates per episode
- **Uncertainty Weight**: Reduced to 0.12 for more stable learning
- **Physics Weight**: Reduced to 0.03 with adaptive reduction
- **Violation Threshold**: Increased to 0.02m (only correct extreme violations)

### Expected Results:
- **Mean SR**: 70-80%+ (up from 50.5%)
- **Variance**: Reduced (std < 20%)
- **Consistency**: 80%+ of episodes >= 80% SR

## Monitoring

Watch the training logs:
```bash
tail -f whitebox_training.log | grep -E "(episode|Success|SR)"
```

Or check the CSV files:
```bash
# Training progress
tail -20 exp_local/NeedlePick-v0/DEX-BlackDROPS-WhiteBox/d100/s1_blackdrops/train.csv

# Evaluation results
tail -20 exp_local/NeedlePick-v0/DEX-BlackDROPS-WhiteBox/d100/s1_blackdrops/eval.csv
```

## Performance Targets

- ✅ **Max SR**: 100% (already achieved)
- 🎯 **Mean SR**: 80%+ (target)
- 🎯 **Std Dev**: < 20% (target)
- 🎯 **Episodes >= 80%**: 80%+ (target)

