# Minimal WhiteBox Intervention Configuration

## Philosophy: "Guide, Don't Control"

The WhiteBox should provide **minimal guidance** without interfering with the agent's natural learning process. This configuration prioritizes **stability** and **consistency** over aggressive optimization.

## Key Principles

1. **Minimal Intervention**: Very low physics weight (0.012) - WhiteBox guides, not controls
2. **Very Lenient Constraints**: Penalties reduced by 30-50% to minimize interference
3. **Balanced Learning**: Moderate learning rates and update frequency for stability
4. **Smooth Transitions**: Extended phase boundaries for gradual adaptation
5. **Conservative Fine-Tuning**: Moderate late-phase adjustments to prevent instability

## Configuration Changes

### 1. Learning Rates (Balanced)
- **Actor LR**: 9e-4 → **7.5e-4** (-16.7%)
- **Critic LR**: 1.3e-3 → **1.1e-3** (-15.4%)
- **Update Epoch**: 100 → **75** (-25%)
- **Aux Weight**: 5.5 → **5.2** (-5.5%)

**Rationale**: Reduced from aggressive settings to prevent instability and variance.

### 2. Exploration (Balanced)
- **Uncertainty Max Weight**: 0.22 → **0.18** (-18.2%)
- **Uncertainty Anneal**: 18000-40000 → **15000-35000** updates

**Rationale**: Moderate exploration prevents over-exploration that can cause instability.

### 3. Late-Phase Fine-Tuning (Conservative)
- **Late Phase SR Threshold**: 0.85 → **0.87** (+2.4%)
- **Update Multiplier**: 2.0x → **1.6x** (-20%)
- **Replay K Boost**: 3x → **2.5x** (-16.7%)
- **Tau Scale**: 0.7 → **0.75** (+7.1%)

**Rationale**: More conservative fine-tuning prevents aggressive changes that cause regressions.

### 4. Phase Boundaries (Extended)
- **Phase 1 End**: 700 → **750 episodes** (+7.1%)
- **Phase 2 End**: 1300 → **1500 episodes** (+15.4%)

**Rationale**: Extended phases allow smoother transitions and more stable learning.

### 5. WhiteBox Intervention (MINIMAL)
- **Physics Weight**: 0.025 → **0.012** (-52% - VERY LOW)
- **Constraint Penalty**: 0.003 → **0.002** (-33.3%)
- **Workspace Penalty**: 0.03 → **0.02** (-33.3%)
- **Collision Penalty**: 0.06 → **0.04** (-33.3%)
- **Max Step Size**: 0.28 → **0.30** (+7.1%)
- **Violation Threshold**: 0.06m → **0.08m** (+33.3%)

**Rationale**: Minimal intervention - WhiteBox only corrects major violations, doesn't interfere with normal learning.

### 6. Adaptive Mechanisms (Balanced)
- **Adaptive LR Threshold**: 0.88 → **0.87** (-1.1%)
- **Uncertainty Cutoff SR**: 0.88 → **0.85** (-3.4%)
- **Adaptive LR Range**: 0.25-1.1x (was 0.2-1.2x)
- **Baseline SR**: 0.88 → **0.86** (-2.3%)

**Rationale**: More conservative adaptive mechanisms prevent sudden changes.

## Phase Schedule

### Phase 1: Episodes 0-750
- **DEX + BlackDROPS only**
- WhiteBox: **DISABLED**
- Uncertainty: **ENABLED** (moderate exploration, 0.18 weight)
- **Goal**: Learn robust policy naturally

### Phase 2: Episodes 750-1500
- **DEX + BlackDROPS + WhiteBox**
- WhiteBox: **ENABLED** (minimal intervention, 0.012 weight)
- Uncertainty: **DISABLED** (pure exploitation)
- **Goal**: Refine policy with minimal physics guidance

### Phase 3: Episodes 1500+
- **DEX + BlackDROPS + WhiteBox**
- WhiteBox: **ENABLED** (adaptive, reduces as performance improves)
- Uncertainty: **DISABLED**
- **Late-Phase Fine-Tuning**: **ACTIVE** (when SR ≥87%)
  - 1.6x update frequency (120 epochs)
  - 2.5x HER samples
  - Balanced target updates (0.75x tau)
- **Goal**: Stable fine-tuning to 90%+ Mean SR

## Expected Performance

### Stability Improvements
- **Reduced Variance**: Smaller SR range (less dramatic swings)
- **Fewer Regressions**: More stable learning curve
- **Smoother Transitions**: Gradual phase changes
- **Consistent Performance**: Less fluctuation in late stages

### Performance Targets
- **Early Stage (0-500)**: 50-60%+ Mean SR (stable improvement)
- **Mid Stage (500-1000)**: 80-85%+ Mean SR (consistent)
- **Late Stage (1000+)**: 90-95%+ Mean SR (stable high performance)
- **Overall**: **90%+ Mean SR** with **low variance**

## Comparison with Previous Config

| Parameter | Previous (Aggressive) | Current (Minimal) | Change |
|-----------|----------------------|-------------------|--------|
| Physics Weight | 0.025 | 0.012 | -52% |
| Update Epoch | 100 | 75 | -25% |
| Late Phase Multiplier | 2.0x | 1.6x | -20% |
| Constraint Penalty | 0.003 | 0.002 | -33% |
| Violation Threshold | 0.06m | 0.08m | +33% |
| Phase 1 End | 700 | 750 | +7% |
| Phase 2 End | 1300 | 1500 | +15% |

## Training Command

```bash
cd "/Users/hemanatharumugam/Documents/Avatar creation/DEX/DEX"
conda activate dex

python whitebox/train_dex_blackdrops_whitebox.py \
    agent=dex_blackdrops_whitebox \
    task=NeedlePick-v0 \
    num_demo=100 \
    n_train_steps=100001 \
    use_wb=false \
    seed=7
```

## Monitoring Checklist

After training, verify:
- [ ] Stable learning curve (no major regressions)
- [ ] Low variance (consistent performance)
- [ ] Smooth phase transitions
- [ ] Early stage: 50-60%+ Mean SR
- [ ] Mid stage: 80-85%+ Mean SR
- [ ] Late stage: 90-95%+ Mean SR
- [ ] Overall: 90%+ Mean SR
- [ ] Consistency: 80%+ evaluations ≥90% SR

## Key Success Factors

1. **Minimal Intervention**: WhiteBox weight is very low (0.012)
2. **Lenient Constraints**: Only major violations are corrected
3. **Balanced Learning**: Moderate rates prevent instability
4. **Smooth Transitions**: Extended phases allow gradual adaptation
5. **Conservative Fine-Tuning**: Moderate adjustments prevent regressions

## Notes

- This configuration prioritizes **stability** over aggressive optimization
- WhiteBox provides **guidance**, not control
- The agent learns naturally with minimal interference
- Target: **90%+ Mean SR** with **low variance** and **high consistency**

