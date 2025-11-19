# Half White Box Method - All Files

This folder contains all files related to the Half White Box Method integration.

## Folder Structure

```
whitebox/
├── README.md                              # This file
├── train_dex_blackdrops_whitebox.py       # Training script
├── dex_blackdrops_whitebox.py             # Hybrid agent (copy)
├── dex_blackdrops_whitebox.yaml           # Configuration (copy)
├── WHITEBOX_INTEGRATION.md                # Detailed integration guide
├── WHITEBOX_SETUP_SUMMARY.md              # Quick setup summary
└── dex_whitebox_module/                   # Python module files
    ├── __init__.py
    ├── physics_guidance.py
    ├── kinematics_wrapper.py
    └── task_physics/
        ├── __init__.py
        ├── base_task_physics.py
        ├── needle_pick_physics.py
        ├── peg_transfer_physics.py
        └── tissue_manipulation_physics.py
```

## Important Note

The actual Python module is located at `dex/whitebox/` in the main codebase (required for imports).

The files in this folder are:
- **Training script**: Use this to train with white box method
- **Agent file**: Reference copy (actual is in `dex/agents/`)
- **Config file**: Reference copy (actual is in `dex/configs/agent/`)
- **Module files**: Reference copies (actual is in `dex/whitebox/`)

## Quick Start

```bash
# From the DEX root directory (WandB disabled by default)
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

## Documentation

- **WHITEBOX_INTEGRATION.md**: Complete integration guide
- **WHITEBOX_SETUP_SUMMARY.md**: Quick reference and setup summary

## Files Location in Main Codebase

- Module: `dex/whitebox/`
- Agent: `dex/agents/dex_blackdrops_whitebox.py`
- Config: `dex/configs/agent/dex_blackdrops_whitebox.yaml`
- Factory: `dex/agents/factory.py` (updated to register agent)

