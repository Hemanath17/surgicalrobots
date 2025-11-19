# Monitoring Minimal Intervention WhiteBox Training

## Training Started ✅

**Configuration:**
- **WhiteBox**: Enabled with minimal intervention
- **Physics Weight**: 0.005 (extremely small)
- **Disables at**: Episode ~100
- **Violation Threshold**: 0.08m (extreme cases only)
- **Seed**: 2 (fresh run)

## Monitor Training Progress

### Real-time Log Monitoring
```bash
# Watch training log
tail -f whitebox_training_minimal.log | grep -E "(episode|Success|SR|F:)"
```

### Check Training CSV
```bash
# Latest training episodes
tail -20 exp_local/NeedlePick-v0/DEX-BlackDROPS-WhiteBox/d100/s2_blackdrops/train.csv
```

### Check Evaluation Results
```bash
# Evaluation progress
tail -20 exp_local/NeedlePick-v0/DEX-BlackDROPS-WhiteBox/d100/s2_blackdrops/eval.csv
```

### Quick Performance Check
```bash
# Check current performance
python -c "
import pandas as pd
import os
eval_csv = 'exp_local/NeedlePick-v0/DEX-BlackDROPS-WhiteBox/d100/s2_blackdrops/eval.csv'
if os.path.exists(eval_csv):
    df = pd.read_csv(eval_csv)
    print(f'Evaluations: {len(df)}')
    if len(df) > 0:
        print(f'Mean SR: {df[\"episode_sr\"].mean():.2%}')
        print(f'Max SR: {df[\"episode_sr\"].max():.2%}')
        print(f'Latest SR: {df[\"episode_sr\"].iloc[-1]:.2%}')
else:
    print('Evaluation CSV not found yet - training in progress')
"
```

## Expected Progress

### Early Training (Episodes 0-100)
- Physics weight: 0.005 (minimal)
- Physics corrections: < 1% of actions
- Success rate: Should start improving

### Mid Training (Episodes 100-500)
- Physics weight: ~0.0 (disabled)
- Pure learning mode
- Success rate: Should reach 50-70%

### Late Training (Episodes 500-2000)
- Pure learning (no physics)
- Success rate: Should reach 85%+
- Mean SR: Target 85%+

## Key Metrics to Watch

1. **Success Rate**: Should steadily increase
2. **Mean SR**: Target 85%+ by episode 2000
3. **Variance**: Should be low (std < 20%)
4. **Physics Corrections**: Should be < 1% after episode 100

## Stop Training

```bash
# Find and stop training process
pkill -f "train_dex_blackdrops_whitebox"
```

## Compare Results

After training completes, compare with baseline:

```bash
# Generate comparison plot
python compare_whitebox.py \
    --task NeedlePick-v0 \
    --demo 100 \
    --seed 2 \
    --save compare_minimal_intervention.png
```

## Troubleshooting

If mean SR < 85%:
1. Check if physics is interfering (should be < 1% corrections)
2. Verify hyperparameters match baseline
3. Consider further reducing physics weight
4. Check training logs for errors

