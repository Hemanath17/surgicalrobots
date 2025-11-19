# Phased Training Strategy Implementation

## Strategy Overview

### Phase 1: Episodes 0-750
- **DEX + BlackDROPS only**
- WhiteBox: **DISABLED**
- Uncertainty: **ENABLED** (full exploration)
- **Goal**: Learn basic policy without physics interference

### Phase 2: Episodes 750-1500
- **DEX + BlackDROPS + WhiteBox**
- WhiteBox: **ENABLED** (physics guidance for refinement)
- Uncertainty: **DISABLED** (no exploration - pure exploitation)
- **Goal**: Refine learned policy with physics constraints

### Phase 3: Episodes 1500+
- **DEX + BlackDROPS + WhiteBox**
- WhiteBox: **ENABLED**
- Uncertainty: **DISABLED** (or minimal)
- **Goal**: Fine-tune and stabilize

## Implementation Details

### 1. Episode Tracking
- Trainer passes `global_episode` to agent via `set_current_episode()`
- Agent tracks current episode and adjusts behavior accordingly

### 2. Conditional WhiteBox
- `_should_use_whitebox()`: Returns True only after episode 750
- Physics guidance only active in Phase 2+

### 3. Conditional Uncertainty
- `_should_use_uncertainty()`: 
  - Phase 1 (0-750): True (exploration)
  - Phase 2 (750-1500): False (no exploration)
  - Phase 3 (1500+): Configurable (default: False)

### 4. Configuration
```yaml
phased_training:
  enabled: true
  phase1_end_episode: 750
  phase2_end_episode: 1500
  phase3_enable_uncertainty: false
```

## Expected Performance

**Phase 1 (0-750)**:
- Learn like baseline DEX-BlackDROPS
- Expected: Reach ~70-80% SR

**Phase 2 (750-1500)**:
- Physics refines learned policy
- No exploration noise = stable refinement
- Expected: Improve from 70-80% to 85%+

**Phase 3 (1500+)**:
- Stable fine-tuning
- Expected: Maintain 85%+ SR

## Training Command

```bash
cd "/Users/hemanatharumugam/Documents/Avatar creation/DEX/DEX"
conda activate dex

# Train with phased strategy (2000 episodes)
python whitebox/train_dex_blackdrops_whitebox.py \
    agent=dex_blackdrops_whitebox \
    task=NeedlePick-v0 \
    num_demo=100 \
    n_train_steps=100001 \
    use_wb=false \
    seed=3
```

## Why This Should Work

1. **Phase 1**: Learn without interference (like baseline)
2. **Phase 2**: Physics refines without exploration noise
3. **Phase 3**: Stable fine-tuning
4. **Result**: Best of both worlds - learn first, then refine

