# Half White Box Method Integration Guide

## Overview

This document describes the integration of the **Half White Box Method** into the DEX + BlackDROPS framework. The white box method combines known physics (robot kinematics, workspace constraints, task-specific knowledge) with learned policies to achieve better sample efficiency and higher success rates.

## Architecture

### Components

1. **Physics Guidance Module** (`dex/whitebox/physics_guidance.py`)
   - Validates actions against physics constraints
   - Applies workspace boundaries
   - Enforces action magnitude limits
   - Provides physics-based penalties and bonuses

2. **Kinematics Wrapper** (`dex/whitebox/kinematics_wrapper.py`)
   - Workspace boundary checking
   - Action magnitude validation
   - Reachability estimation

3. **Task-Specific Physics Handlers** (`dex/whitebox/task_physics/`)
   - **NeedlePickPhysics**: Grasp pose constraints, approach angles
   - **PegTransferPhysics**: Insertion constraints, alignment tolerances
   - **TissueManipulationPhysics**: Force limits, gentle manipulation

4. **Hybrid Agent** (`dex/agents/dex_blackdrops_whitebox.py`)
   - Combines DEX + BlackDROPS + WhiteBox
   - Integrates physics validation into action selection
   - Adds physics penalties to actor loss

## Quick Start

### 1. Training

```bash
# NeedlePick task (WandB disabled by default)
python whitebox/train_dex_blackdrops_whitebox.py agent=dex_blackdrops_whitebox task=NeedlePick-v0 num_demo=100

# PegTransfer task
python whitebox/train_dex_blackdrops_whitebox.py agent=dex_blackdrops_whitebox task=PegTransfer-v0 num_demo=100

# Tissue manipulation (GauzeRetrieve)
python whitebox/train_dex_blackdrops_whitebox.py agent=dex_blackdrops_whitebox task=GauzeRetrieve-v0 num_demo=100

# To enable WandB, add use_wb=True
python whitebox/train_dex_blackdrops_whitebox.py agent=dex_blackdrops_whitebox task=NeedlePick-v0 use_wb=True num_demo=100
```

### 2. Configuration

The white box configuration is in `dex/configs/agent/dex_blackdrops_whitebox.yaml`:

```yaml
whitebox:
  enabled: true
  use_kinematics: true
  use_workspace_constraints: true
  physics_weight: 0.3  # Weight for physics guidance
  physics_anneal_start: 10000
  physics_anneal_end: 40000
  
  task_physics:
    needle_pick:
      enabled: true
      grasp_tolerance: 0.05
      approach_angle_tolerance: 0.2
      # ... more parameters
```

### 3. Customization

You can override white box parameters via command line:

```bash
python whitebox/train_dex_blackdrops_whitebox.py \
    agent=dex_blackdrops_whitebox \
    task=NeedlePick-v0 \
    agent.whitebox.enabled=true \
    agent.whitebox.physics_weight=0.4 \
    agent.whitebox.task_physics.needle_pick.grasp_tolerance=0.1
```

## How It Works

### Action Validation Flow

1. **Policy generates action** (from DEX actor network)
2. **Physics validation**:
   - Check workspace boundaries
   - Validate action magnitude
   - Apply task-specific constraints
3. **Action correction**:
   - Project invalid actions to nearest valid actions
   - Clip to workspace bounds
   - Limit step sizes
4. **Return corrected action**

### Training Integration

1. **Actor Loss**: Physics penalties added for constraint violations
2. **Critic Updates**: Physics guidance bonus can be added to Q-values
3. **Action Selection**: Actions are validated and corrected before execution

### Physics Weight Annealing

- **Early training** (0-10k updates): High physics weight (0.3) - strong guidance
- **Mid training** (10k-40k updates): Annealing physics weight - gradual transition
- **Late training** (40k+ updates): Zero physics weight - pure learning

This allows the agent to:
- Start with strong physics guidance for safe exploration
- Gradually learn from experience
- Achieve optimal performance through pure learning in late stage

## Task-Specific Physics

### NeedlePick

**Constraints**:
- Grasp approach angle tolerance
- Optimal grasp height above needle
- Approach speed limits

**Guidance**:
- Suggests approaching needle from above
- Slows down when near needle
- Closes gripper at optimal distance

### PegTransfer

**Constraints**:
- Vertical insertion angle tolerance
- Insertion speed limits
- Horizontal movement speed

**Guidance**:
- Suggests vertical approach for insertion
- Limits insertion speed
- Minimizes orientation changes during insertion

### Tissue Manipulation

**Constraints**:
- Force limits to prevent damage
- Torque limits
- Gentle approach speeds

**Guidance**:
- Suggests gentle approach
- Limits grasp force
- Maintains stable manipulation

## Expected Performance

### Success Rate Targets

- **Episode 1000+**: 100% success rate (consistent)
- **Sample Efficiency**: 20-30% improvement over DEX-BlackDROPS
- **Safety**: Zero workspace violations, zero force limit violations

### Metrics Tracked

- `physics_constraint_rate`: Fraction of actions that violated constraints
- `physics_workspace_violations`: Rate of workspace boundary violations
- `whitebox_physics_corrected`: Number of actions corrected by physics
- `whitebox_task_corrected`: Number of actions corrected by task physics

## Troubleshooting

### Issue: Physics constraints too strict

**Solution**: Reduce `physics_weight` or adjust constraint tolerances:

```yaml
agent.whitebox.physics_weight=0.2
agent.whitebox.task_physics.needle_pick.grasp_tolerance=0.1
```

### Issue: Physics not being applied

**Check**:
1. `agent.whitebox.enabled=true`
2. Task name is correctly detected (check logs)
3. Workspace limits are set correctly

### Issue: Performance not improving

**Try**:
1. Adjust physics weight schedule (earlier/later annealing)
2. Tune task-specific parameters
3. Check if constraints are too restrictive

## Advanced Configuration

### Custom Task Physics

To add physics for a new task:

1. Create new file in `dex/whitebox/task_physics/your_task_physics.py`
2. Inherit from `BaseTaskPhysics`
3. Implement `validate_task_action()` and `compute_task_guidance()`
4. Register in `dex/whitebox/task_physics/__init__.py`
5. Add configuration in `dex_blackdrops_whitebox.yaml`

### Disabling White Box

To train without white box (fallback to DEX-BlackDROPS):

```bash
python whitebox/train_dex_blackdrops_whitebox.py \
    agent=dex_blackdrops_whitebox \
    task=NeedlePick-v0 \
    agent.whitebox.enabled=false
```

## File Structure

```
dex/
├── whitebox/
│   ├── __init__.py
│   ├── physics_guidance.py      # Core physics validation
│   ├── kinematics_wrapper.py    # Kinematics utilities
│   └── task_physics/
│       ├── __init__.py
│       ├── base_task_physics.py
│       ├── needle_pick_physics.py
│       ├── peg_transfer_physics.py
│       └── tissue_manipulation_physics.py
├── agents/
│   └── dex_blackdrops_whitebox.py  # Hybrid agent
└── configs/
    └── agent/
        └── dex_blackdrops_whitebox.yaml  # Configuration
```

## Next Steps

1. **Train on your tasks**: Start with default configuration
2. **Monitor metrics**: Watch physics constraint rates and success rates
3. **Tune parameters**: Adjust physics weights and task-specific parameters
4. **Achieve 100% success**: Fine-tune for consistent 100% success rate after episode 1000+

## Questions?

If you need to discuss integration details or have questions about:
- Physics parameter tuning
- Task-specific constraints
- Performance optimization
- Custom physics handlers

Please refer to the code comments or ask for clarification.

