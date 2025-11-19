# Configuration for 85% Mean SR Target

## Requirements

- **Phase 1 (Episodes 0-1000)**: DEX + BlackDROPS only (no WhiteBox)
- **Phase 2 (Episodes 1000+)**: Add WhiteBox with exactly 1% intervention
- **Target Performance**:
  - Phase 1: 80% SR
  - Phase 2 (1000-1500): 85% SR
  - Phase 3 (1500+): 90% SR
  - Episodes 1950-2000: 100% SR
  - **Overall Mean SR: 85%**

## Configuration Changes

### Phase Boundaries
- **Phase 1 End**: 1000 episodes (DEX+BlackDROPS only)
- **Phase 2 End**: 1500 episodes (Add WhiteBox 1%)
- **Phase 3**: 1500+ episodes (WhiteBox 1%, fine-tuning)

### WhiteBox Intervention
- **Physics Weight**: 0.01 (EXACTLY 1% - HARD-CODED)
- **Adaptive Weight**: DISABLED (keep at exactly 1%)
- **Physics Anneal Start**: 1000 (aligned with phase boundary)
- **Physics Anneal End**: 1500 (aligned with phase boundary)

### Learning Parameters
- **Actor LR**: 7e-4
- **Critic LR**: 1e-3
- **Update Epoch**: 50
- **Uncertainty Max Weight**: 0.15 (match baseline)
- **Noise Eps**: 0.1

### Constraint Penalties (Very Lenient for 1% Intervention)
- **Constraint Penalty**: 0.001
- **Workspace Penalty**: 0.01
- **Collision Penalty**: 0.02
- **Max Step Size**: 0.25
- **Violation Threshold**: 0.05m

## Implementation Details

### Hard-Coded Physics Weight
The physics weight is hard-coded to stay at exactly 1% (0.01) after episode 1000:
- Before episode 1000: 0% (WhiteBox disabled)
- After episode 1000: 1% (WhiteBox enabled, exactly 0.01)

This is implemented in `physics_guidance.py` with a hard-coded check:
```python
if not self.adaptive_physics_weight and abs(self.physics_weight - 0.01) < 1e-6:
    if self.n_updates >= self.physics_anneal_start:
        return 0.01  # HARD-CODED: Exactly 1% intervention
    else:
        return 0.0  # No intervention before episode 1000
```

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
    seed=8
```

## Expected Performance Progression

| Episode Range | Target SR | WhiteBox | Notes |
|--------------|-----------|----------|-------|
| 0-1000 | 80% | Disabled | DEX+BlackDROPS only |
| 1000-1500 | 85% | 1% | Add WhiteBox intervention |
| 1500-1950 | 90% | 1% | Fine-tuning with WhiteBox |
| 1950-2000 | 100% | 1% | Peak performance |

## Monitoring

After training, verify:
- [ ] Phase 1 (0-1000): Mean SR ≥80%
- [ ] Phase 2 (1000-1500): Mean SR ≥85%
- [ ] Phase 3 (1500+): Mean SR ≥90%
- [ ] Episodes 1950-2000: SR = 100%
- [ ] Overall Mean SR: 85%

