# WhiteBox Activation Refactoring Summary

## Overview

The `_should_use_whitebox()` method has been completely refactored to be **fully config-driven** with no hardcoding. The new implementation automatically detects task types, uses rolling success rate and uncertainty collapse for adaptive activation, and exposes all thresholds via configuration.

## Key Changes

### 1. Automatic MetaWorld Task Detection

**Before**: Task names were hardcoded in multiple places  
**After**: Uses `is_metaworld_task()` utility function for automatic detection

```python
# Auto-disable for MetaWorld tasks
if task_name and is_metaworld_task(task_name):
    return False
```

**Location**: `_should_use_whitebox()` line 737

### 2. Config-Driven Phase 3/4 Activation

**Before**: Phase 3/4 WhiteBox was hardcoded as `false` in config  
**After**: Uses config flags `phase3_whitebox_enabled` and `phase4_whitebox_enabled`

```yaml
phased_training:
  phase3_whitebox_enabled: true  # Enable in Phase 3 (SurRoL only)
  phase4_whitebox_enabled: true  # Enable in Phase 4 (SurRoL only)
```

**Location**: `_should_use_whitebox()` lines 791-792

### 3. Rolling Success Rate Tracking

**New Feature**: Windowed rolling average of evaluation success rate

```python
def _get_rolling_success_rate(self):
    """Compute rolling average SR over configurable window."""
    window_size = self.adaptive_activation_cfg.rolling_sr_window_size
    recent_srs = self.eval_sr_history[-window_size:]
    return sum(recent_srs) / len(recent_srs)
```

**Config**:
```yaml
adaptive_activation:
  rolling_sr_window_size: 5  # Window size for rolling SR
  rolling_sr_threshold: 0.70  # Enable if rolling SR < threshold
```

**Location**: `_get_rolling_success_rate()` lines 853-870

### 4. Uncertainty Mean Tracking

**New Feature**: Tracks uncertainty mean over recent updates for collapse detection

```python
# In update_actor():
uncertainty_mean_batch = raw_uncertainty.mean().item()
self.uncertainty_history.append(uncertainty_mean_batch)
# Maintain window size
if len(self.uncertainty_history) > window_size:
    self.uncertainty_history.pop(0)
self.uncertainty_mean = sum(self.uncertainty_history) / len(self.uncertainty_history)
```

**Config**:
```yaml
adaptive_activation:
  uncertainty_mean_window_size: 100  # Window size for uncertainty tracking
  uncertainty_collapse_threshold: 0.10  # Enable if uncertainty < threshold
```

**Location**: 
- Tracking: `update_actor()` lines 1477-1487
- Retrieval: `_get_uncertainty_mean()` lines 872-889

### 5. Adaptive Activation Logic

**New Feature**: Enable WhiteBox when uncertainty collapsed AND SR below target

```python
def _check_adaptive_activation_conditions(self):
    uncertainty_collapsed = uncertainty_mean < uncertainty_collapse_threshold
    sr_below_target = rolling_sr < sr_target
    sr_below_threshold = rolling_sr < rolling_sr_threshold
    
    # Activate if: (uncertainty collapsed AND SR < target) OR (SR < threshold)
    return (uncertainty_collapsed and sr_below_target) or sr_below_threshold
```

**Config**:
```yaml
adaptive_activation:
  enabled: true
  uncertainty_collapse_threshold: 0.10
  sr_target: 0.85
  rolling_sr_threshold: 0.70
  min_evaluations_for_activation: 3
```

**Location**: `_check_adaptive_activation_conditions()` lines 817-851

## Configuration Structure

### New Config Section: `whitebox.phased_training.adaptive_activation`

```yaml
whitebox:
  phased_training:
    # Phase boundaries (config-driven)
    phase1_end_episode: 1000
    phase2_end_episode: 1200
    phase3_end_episode: 2500
    phase4_end_episode: 3000  # Optional
    
    # Phase enable flags (config-driven)
    phase3_whitebox_enabled: true
    phase4_whitebox_enabled: true
    
    # Adaptive activation (new)
    adaptive_activation:
      enabled: true
      rolling_sr_window_size: 5
      rolling_sr_threshold: 0.70
      uncertainty_mean_window_size: 100
      uncertainty_collapse_threshold: 0.10
      sr_target: 0.85
      min_evaluations_for_activation: 3
```

## Activation Flow

```
1. Check MetaWorld task → Auto-disable if MetaWorld
2. Check global enabled flag → Disable if globally disabled
3. Check maintenance mode → Disable if 100% SR maintenance active
4. Check fallback mode → Disable if fallback triggered
5. Check phase boundaries:
   - Phase 1: Always block
   - Phase 2: Gradual transition (if adaptive conditions met)
   - Phase 3/4: Enable if:
     a) Config says enabled for phase
     b) Adaptive conditions met (uncertainty collapsed AND SR < target)
```

## Removed Hardcoding

### Before (Hardcoded):
- Task names: `'needle' in task_name`, `'gauze' in task_name`, etc.
- Episode numbers: Fixed phase boundaries
- Thresholds: Hardcoded SR thresholds (0.70, 0.75, etc.)
- Phase enable flags: Hardcoded `phase3_whitebox_enabled: false`

### After (Config-Driven):
- Task detection: `is_metaworld_task()` utility (no hardcoding)
- Episode numbers: All from config (`phase1_end_episode`, etc.)
- Thresholds: All from config (`rolling_sr_threshold`, `sr_target`, etc.)
- Phase enable flags: From config (`phase3_whitebox_enabled`, `phase4_whitebox_enabled`)

## Initialization Changes

### New Tracking Variables

```python
# In __init__():
self.uncertainty_history = []  # Track uncertainty values
self.uncertainty_mean = None  # Current mean uncertainty

# New config structure:
self.adaptive_activation_cfg = AttrDict(
    enabled=True,
    rolling_sr_window_size=5,
    rolling_sr_threshold=0.70,
    uncertainty_mean_window_size=100,
    uncertainty_collapse_threshold=0.10,
    sr_target=0.85,
    min_evaluations_for_activation=3
)
```

**Location**: `__init__()` lines 241-256

## Code References

### Main Method
```714:815:dex/agents/dex_blackdrops_whitebox.py
def _should_use_whitebox(self):
    # Refactored implementation
```

### Helper Methods
```817:851:dex/agents/dex_blackdrops_whitebox.py
def _check_adaptive_activation_conditions(self):
    # Adaptive activation logic
```

```853:870:dex/agents/dex_blackdrops_whitebox.py
def _get_rolling_success_rate(self):
    # Rolling SR computation
```

```872:889:dex/agents/dex_blackdrops_whitebox.py
def _get_uncertainty_mean(self):
    # Uncertainty mean computation
```

### Uncertainty Tracking
```1477:1487:dex/agents/dex_blackdrops_whitebox.py
# In update_actor(): Track uncertainty mean
```

## Testing Checklist

- [ ] MetaWorld tasks: WhiteBox auto-disabled
- [ ] SurRoL tasks: WhiteBox enabled in Phase 3/4
- [ ] Rolling SR: Computed correctly with configurable window
- [ ] Uncertainty mean: Tracked and updated correctly
- [ ] Adaptive activation: Triggers when uncertainty < threshold AND SR < target
- [ ] Config-driven: All thresholds from config, no hardcoding
- [ ] Phase boundaries: All from config, no hardcoding

## Migration Notes

### For Existing Configs

If you have existing configs with hardcoded values, update them to use the new structure:

**Old**:
```yaml
phase3_whitebox_enabled: false  # Hardcoded disable
```

**New**:
```yaml
phased_training:
  phase3_whitebox_enabled: true  # Config-driven enable
  adaptive_activation:
    enabled: true
    rolling_sr_threshold: 0.70
    uncertainty_collapse_threshold: 0.10
    sr_target: 0.85
```

### Backward Compatibility

The old `_check_adaptive_activation()` method is still present for backward compatibility but is **not used** by the new `_should_use_whitebox()` method. The new method uses `_check_adaptive_activation_conditions()` instead.

## Benefits

1. **No Hardcoding**: All thresholds and phase boundaries are config-driven
2. **Automatic Task Detection**: MetaWorld tasks automatically disable WhiteBox
3. **Adaptive Activation**: WhiteBox activates based on performance and uncertainty collapse
4. **Configurable**: All parameters exposed via YAML config
5. **Maintainable**: Clear separation of concerns, easier to modify

## Impact on Other Agents

**No Impact**: Changes are isolated to `DEXBlackDROPSWhiteBox` class only. Other agents (`DEX`, `DEXBlackDROPS`) are unaffected.


