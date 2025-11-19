# File Organization - White Box Method

## Overview

All white box method files are organized in two locations:

1. **`whitebox/` folder** (this folder) - All white box files for easy access
2. **Main codebase** - Files in their proper locations for Python imports

## File Locations

### In `whitebox/` Folder (This Folder)
- `train_dex_blackdrops_whitebox.py` - Training script
- `dex_blackdrops_whitebox.py` - Agent file (copy)
- `dex_blackdrops_whitebox.yaml` - Config file (copy)
- `WHITEBOX_INTEGRATION.md` - Integration guide
- `WHITEBOX_SETUP_SUMMARY.md` - Setup summary
- `dex_whitebox_module/` - Module files (copies)
- `README.md` - This folder's documentation

### In Main Codebase (Required for Imports)

#### Python Module
- `dex/whitebox/__init__.py`
- `dex/whitebox/physics_guidance.py`
- `dex/whitebox/kinematics_wrapper.py`
- `dex/whitebox/task_physics/__init__.py`
- `dex/whitebox/task_physics/base_task_physics.py`
- `dex/whitebox/task_physics/needle_pick_physics.py`
- `dex/whitebox/task_physics/peg_transfer_physics.py`
- `dex/whitebox/task_physics/tissue_manipulation_physics.py`

#### Agent
- `dex/agents/dex_blackdrops_whitebox.py`

#### Configuration
- `dex/configs/agent/dex_blackdrops_whitebox.yaml`

#### Factory (Updated)
- `dex/agents/factory.py` - Registered `DEX-BlackDROPS-WhiteBox`

## Why Two Locations?

- **`whitebox/` folder**: Easy access to all white box files in one place
- **Main codebase locations**: Required for Python imports to work correctly

## Usage

### Training (from DEX root)
```bash
# Option 1: Use file from whitebox folder (WandB disabled by default)
python whitebox/train_dex_blackdrops_whitebox.py \
    agent=dex_blackdrops_whitebox \
    task=NeedlePick-v0 \
    num_demo=100

# To enable WandB, add use_wb=True
python whitebox/train_dex_blackdrops_whitebox.py \
    agent=dex_blackdrops_whitebox \
    task=NeedlePick-v0 \
    use_wb=True \
    num_demo=100
```

## Important Notes

1. **Python imports require files in `dex/` structure** - Don't delete those!
2. **Files in `whitebox/` folder are for organization** - They're copies/references
3. **Training script can be run from either location** - Just adjust the path

## File Status

✅ All files created and organized
✅ Module files in `dex/whitebox/` (for imports)
✅ Agent registered in factory
✅ Config file in proper location
✅ Training script ready to use
✅ Documentation complete

