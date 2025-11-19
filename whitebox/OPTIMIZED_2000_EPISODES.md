# Optimized Configuration for 2000 Episodes (85%+ SR Target)

## Changes Made

### 1. Training Duration
- **Episodes**: 2000 (100,000 steps)
- **Previous**: 4000 episodes
- **Reason**: Optimize for faster convergence

### 2. Physics Weight (Faster Disable)
- **Physics Weight**: 0.005 → **0.003** (even smaller)
- **Physics Anneal Start**: 500 → **200** (earlier)
- **Physics Anneal End**: 5000 → **2500** (disables at episode ~50)
- **Reason**: Remove physics interference earlier for faster learning

### 3. Uncertainty Schedule (Faster Convergence)
- **Uncertainty Anneal Start**: 15000 → **10000** (earlier transition)
- **Uncertainty Anneal End**: 30000 → **25000** (more exploitation time)
- **Reason**: Transition to exploitation earlier for faster convergence

## Expected Performance

**Target:**
- **Mean SR**: 85%+ by episode 2000
- **Latest SR**: 85%+ at final evaluation
- **Consistency**: 80%+ of evaluations >= 85%

**Timeline:**
- Episodes 0-50: Physics weight 0.003 (minimal)
- Episodes 50-2000: Physics disabled (pure learning)
- Episode 2000: Target 85%+ SR

## Training Command

```bash
cd "/Users/hemanatharumugam/Documents/Avatar creation/DEX/DEX"
conda activate dex

# Train for 2000 episodes
python whitebox/train_dex_blackdrops_whitebox.py \
    agent=dex_blackdrops_whitebox \
    task=NeedlePick-v0 \
    num_demo=100 \
    n_train_steps=100001 \
    use_wb=false \
    seed=2
```

Or use the script:
```bash
./whitebox/TRAIN_2000_EPISODES.sh
```

## Key Optimizations

1. **Faster Physics Disable**: Physics disables at episode 50 (vs 100)
2. **Smaller Physics Weight**: 0.003 (vs 0.005) - even less interference
3. **Earlier Uncertainty Transition**: More exploitation time
4. **Shorter Training**: 2000 episodes (vs 4000) - optimized for target

## Monitoring

```bash
# Watch training progress
tail -f whitebox_training_minimal.log | grep -E "(episode|Success|SR)"

# Check evaluation results
tail -20 exp_local/NeedlePick-v0/DEX-BlackDROPS-WhiteBox/d100/s2_blackdrops/eval.csv

# Quick performance check
python -c "
import pandas as pd
eval_csv = 'exp_local/NeedlePick-v0/DEX-BlackDROPS-WhiteBox/d100/s2_blackdrops/eval.csv'
df = pd.read_csv(eval_csv)
print(f'Mean SR: {df[\"episode_sr\"].mean():.2%}')
print(f'Latest SR: {df[\"episode_sr\"].iloc[-1]:.2%}')
"
```

## Comparison After Training

```bash
# Generate comparison plot
python compare_whitebox.py \
    --task NeedlePick-v0 \
    --demo 100 \
    --seed 2 \
    --save compare_2000_episodes.png
```

