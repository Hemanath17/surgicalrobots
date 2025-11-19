# Physics Validation Debugging & Leniency Changes

## Issues Found

1. **Physics constraints too strict** - Blocking valid actions
2. **Task-specific physics too aggressive** - Correcting actions unnecessarily
3. **Penalties too high** - Breaking learning signal
4. **No error handling** - Physics failures could crash training

## Changes Made

### 1. Physics Guidance (`dex/whitebox/physics_guidance.py`)

#### Lenient Workspace Validation
- **Before**: Corrected any workspace violation
- **After**: Only corrects if > 1cm out of bounds
- **Margin**: Reduced from 0.01m to 0.005m

#### Lenient Action Magnitude
- **Before**: Clipped actions > 0.05m
- **After**: Only clips if > 0.15m (3x threshold)
- **Tolerance**: Allows 2x max_step_size before clipping

#### Skip Invalid States
- Added check to skip validation if position is all zeros or NaN
- Prevents false violations from invalid states

### 2. Agent Integration (`dex/agents/dex_blackdrops_whitebox.py`)

#### Fail-Safe Error Handling
- Wrapped physics validation in try-except
- If validation fails, allows action through (prevents breaking learning)

#### Lenient Action Correction
- Only corrects actions if violation is significant (> 1cm difference)
- Task-specific physics only corrects force violations (safety critical)

#### Reduced Penalties
- Penalty scale reduced from 0.1 to 0.01 (10x reduction)
- Only penalizes severe violations (> 2cm out of bounds)

### 3. Configuration (`dex/configs/agent/dex_blackdrops_whitebox.yaml`)

#### Reduced Physics Weight
- **Before**: 0.3
- **After**: 0.05 (6x reduction)

#### Earlier Annealing
- **Before**: 10000-40000 updates
- **After**: 5000-20000 updates (faster transition to pure learning)

#### Reduced Penalties
- **constraint_penalty**: 0.1 → 0.01 (10x reduction)
- **workspace_penalty**: 1.0 → 0.1 (10x reduction)
- **collision_penalty**: 2.0 → 0.2 (10x reduction)

#### Increased Step Size
- **max_step_size**: 0.05m → 0.15m (3x increase)

#### Task-Specific Physics
- **NeedlePick**: DISABLED by default (was causing issues)
- Increased all tolerances if re-enabled

## Expected Impact

1. **Learning should resume** - Physics no longer blocks all actions
2. **Gradual guidance** - Physics provides gentle guidance, not strict constraints
3. **Fail-safe operation** - Errors won't crash training
4. **Better exploration** - Agent can explore more freely

## Testing

To test the changes:

```bash
# Restart training with lenient physics
python whitebox/train_dex_blackdrops_whitebox.py \
    agent=dex_blackdrops_whitebox \
    task=NeedlePick-v0 \
    num_demo=100
```

Monitor:
- Success rate should start improving
- Physics correction rate should be low (< 10%)
- Training should proceed without errors

## Further Adjustments

If still not learning:
1. Disable whitebox completely: `agent.whitebox.enabled=false`
2. Further reduce physics_weight: `agent.whitebox.physics_weight=0.01`
3. Increase max_step_size: `agent.whitebox.max_step_size=0.2`

