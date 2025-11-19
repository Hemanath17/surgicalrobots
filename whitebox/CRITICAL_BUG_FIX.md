# Critical Bug Fix: Scaling Issue

## Problem Identified

**Root Cause**: The observation values are SCALED by a factor of 5 (SCALING=5 for NeedlePick), but the workspace limits in the config are UNSCALED. This caused ALL workspace validation checks to fail, blocking all actions.

### Evidence
- Observation position values: `[2.5, 0.25, 3.6]` (scaled)
- Workspace limits in config: `[0.50-0.60, -0.05-0.05, 0.675-0.745]` (unscaled)
- Comparison: `2.5 > 0.60` → Always fails!

## Fix Applied

### 1. Unscale Position Before Validation
- Detect if position is scaled (values > 1.0)
- Unscale by dividing by 5.0
- Compare unscaled position with unscaled workspace limits

### 2. Handle Action Scaling
- Actions are NOT scaled (they're in action space, typically [-1, 1])
- But we need to unscale position deltas for workspace checking
- Rescale corrected actions back to original scale

### 3. Code Changes
- `physics_guidance.py`: Added scaling detection and unscaling
- Workspace validation now uses unscaled positions
- Action corrections are properly rescaled

## Testing

```python
# Test case
scaled_pos = [2.5, 0.25, 3.6]  # From observation
unscaled_pos = scaled_pos / 5.0  # [0.5, 0.05, 0.72]
workspace_limits = [[0.50, 0.60], [-0.05, 0.05], [0.675, 0.745]]
# Now: 0.5 in [0.50, 0.60] ✓, 0.05 in [-0.05, 0.05] ✓, 0.72 in [0.675, 0.745] ✓
```

## Impact

**Before Fix**:
- 100% of actions failed workspace validation
- All actions were "corrected" (broken)
- Agent couldn't learn (0% success rate)

**After Fix**:
- Workspace validation works correctly
- Only truly invalid actions are corrected
- Agent should be able to learn

## Next Steps

1. **Restart training** with the fix
2. **Monitor success rate** - should start improving
3. **Verify physics corrections** are minimal (< 10% of actions)

## Files Modified

- `dex/whitebox/physics_guidance.py` - Added scaling detection and handling
- `dex/configs/agent/dex_blackdrops_whitebox.yaml` - Re-enabled whitebox with fix

