# DEX: Demonstration-Guided RL with Efficient Exploration for Task Automation of Surgical Robot
This is the official PyTorch implementation of the paper "**Demonstration-Guided Reinforcement Learning with
Efficient Exploration for Task Automation of Surgical Robot**" (ICRA 2023). 
<p align="left">
  <img width="98%" src="docs/resources/dex_teaser.png">
</p>

# Prerequisites
* Ubuntu 18.04
* Python 3.7+


# Installation Instructions

1. Clone this repository.
```bash
git clone --recursive https://github.com/med-air/DEX.git
cd DEX
```

2. Create a virtual environment
```bash
conda create -n dex python=3.8
conda activate dex
```

3. Install packages

```bash
pip3 install -e SurRoL/	# install surrol environments
pip3 install -r requirements.txt
pip3 install -e .
```

4. Then add one line of code at the top of `gym/gym/envs/__init__.py` to register SurRoL tasks:

```python
# directory: anaconda3/envs/dex/lib/python3.8/site-packages/
import surrol.gym
```

# Usage
Commands for DEX and all baselines. WandB logging is disabled by default (`use_wb=False`). To enable WandB, set `use_wb=True` and change the wandb entity in [```train.yaml```](dex/configs/train.yaml#L26) to match your account.

We collect demonstration data via the scripted controllers provided by SurRoL. Take the NeedlePick task as example:
```bash
mkdir SurRoL/surrol/data/demo
python SurRoL/surrol/data/data_generation.py --env NeedlePick-v0 
```
## Training Commands 

### Model Variants

This repository supports multiple model variants. Below are the training commands for each variant on all three tasks:

#### 1. DEX (Baseline)
```bash
# NeedlePick-v0
python3 train.py task=NeedlePick-v0 agent=dex seed=1 num_demo=100 use_wb=False

# PegTransfer-v0
python3 train.py task=PegTransfer-v0 agent=dex seed=1 num_demo=100 use_wb=False

# GauzeRetrieve-v0
python3 train.py task=GauzeRetrieve-v0 agent=dex seed=1 num_demo=100 use_wb=False
```

#### 2. DEX-BlackDROPS (DEX+BD)
```bash
# NeedlePick-v0
python3 train_dex_blackdrops.py agent=dex_blackdrops task=NeedlePick-v0 seed=100 num_demo=100 use_wb=False

# PegTransfer-v0
python3 train_dex_blackdrops.py agent=dex_blackdrops task=PegTransfer-v0 seed=100 num_demo=100 use_wb=False

# GauzeRetrieve-v0
python3 train_dex_blackdrops.py agent=dex_blackdrops task=GauzeRetrieve-v0 seed=100 num_demo=100 use_wb=False
```

#### 3. DEX-BlackDROPS-WhiteBox (DEX+BD+WB)
```bash
# NeedlePick-v0
cd whitebox && python train_dex_blackdrops_whitebox.py agent=dex_blackdrops_whitebox task=NeedlePick-v0 seed=1 num_demo=100 use_wb=False

# PegTransfer-v0
cd whitebox && python train_dex_blackdrops_whitebox.py agent=dex_blackdrops_whitebox task=PegTransfer-v0 seed=1 num_demo=100 use_wb=False

# GauzeRetrieve-v0
cd whitebox && python train_dex_blackdrops_whitebox.py agent=dex_blackdrops_whitebox task=GauzeRetrieve-v0 seed=1 num_demo=100 use_wb=False
```

#### 4. DEX-MetaWorld (DEX+MW)
```bash
# NeedlePick-v0
python -m mw_rl.train_needle_dex task=NeedlePick-v0 seed=100 num_demo=100 use_wb=False

# PegTransfer-v0
python -m mw_rl.train_needle_dex task=PegTransfer-v0 seed=100 num_demo=100 use_wb=False

# GauzeRetrieve-v0
python -m mw_rl.train_needle_dex task=GauzeRetrieve-v0 seed=100 num_demo=100 use_wb=False
```

**Note**: DEX-MetaWorld requires pre-trained MetaWorld weights. If weights don't exist, pre-train first:
```bash
python pretrain_metaworld.py seed=1 +benchmark=MT10
```

#### 5. DEX-BlackDROPS-WhiteBox-MetaWorld (DEX+BD+WB+MW)
```bash
# NeedlePick-v0 (with auto pre-training)
python dex_BD_WB_MW.py task=NeedlePick-v0 agent=dex_blackdrops_whitebox metaworld.enabled=true metaworld.auto_pretrain=true seed=1 num_demo=100 use_wb=False

# PegTransfer-v0 (with auto pre-training)
python dex_BD_WB_MW.py task=PegTransfer-v0 agent=dex_blackdrops_whitebox metaworld.enabled=true metaworld.auto_pretrain=true seed=1 num_demo=100 use_wb=False

# GauzeRetrieve-v0 (with auto pre-training)
python dex_BD_WB_MW.py task=GauzeRetrieve-v0 agent=dex_blackdrops_whitebox metaworld.enabled=true metaworld.auto_pretrain=true seed=1 num_demo=100 use_wb=False

# Fine-tune only (with existing pre-trained weights)
python dex_BD_WB_MW.py task=NeedlePick-v0 agent=dex_blackdrops_whitebox metaworld.enabled=true metaworld.auto_pretrain=false seed=1 num_demo=100 use_wb=False
```

**Note**: Replace `NeedlePick-v0` with `PegTransfer-v0` or `GauzeRetrieve-v0` for other tasks. All commands can be run on other surgical tasks by replacing the task name in the commands.

We also implement synchronous parallelization of RL training, e.g., launch 4 parallel training processes:
```
mpirun -np 4 python -m train agent=dex task=NeedlePick-v0 use_wb=False
```
It should be noted that parallel training will lead to inconsistent performance, which require hyperparameters tuning.


# Starting to Modify the Code
## Modifying the hyperparameters
The default hyperparameters are defined in `dex/configs`, where [```train.yaml```](dex/configs/train.yaml) defines the experiment settings and YAML file in the directory [```agent```](dex/configs/agent) defines the hyperparameters of each method. Modifications to these parameters can be directly defined in the experiment or agent config files, or passed through the terminal command. For example:
```bash
python3 train.py task=NeedleRegrasp-v0 agent=dex use_wb=False batch_size=256 agent.aux_weight=10
```
## Adding a new RL algorithm
The core RL algorithms are implemented within the `BaseAgent` class. For adding a new algorithm, a new file needs to be created in
`dex/agents` and [```BaseAgent```](dex/agents/base.py#L8) needs to be subclassed. In particular, any required
networks (actor, critic etc) need to be constructed and the `update(...)` function and `get_action(...)` needs to be overwritten. For an example, 
see the DDPGBC implementation in [```DDPGBC```](dex/agents/ddpgbc.py#L7). When implementation is done, a registration is needed in [```factory.py```](dex/agents/factory.py) and a config file should also be made in [```agent```](dex/configs/agent) to specify the model parameters. 

## Transfering to other simulation platform
Our code is designed for standard goal-conditioned gym-based environments and can be easily transfered to other platform if provide the same interfaces (e.g., OpenAI gym fetch). If no similar interface is provided, some modifications should be made to make it compatible, e.g., replay buffer and sampling utilities. We will make our code more generalizable in the future.

# Code Navigation

```
dex
  |- agents                # implements core algorithms in agent classes
  |- components            # reusable infrastructure for model training
  |    |- checkpointer.py  # handles saving + loading of model checkpoints
  |    |- normalizer.py    # normalizer for vectorized input
  |    |- logger.py        # implements core logging functionality using wandB
  |
  |- configs               # experiment configs 
  |    |- train.yaml       # configs for rl training
  |    |- eval.yaml        # configs for rl evaluation
  |    |- agent            # configs for each algorithm (dex, ddpg, ddpgbc, etc.)
  |
  |- modules               # reusable architecture components
  |    |- critic.py        # basic critic implementations (eg MLP-based critic)
  |    |- distributions.py # pytorch distribution utils for density model
  |    |- policy.py    	   # basic actor implementations
  |    |- replay_buffer.py # her replay buffer with future sampling strategy
  |    |- sampler.py       # rollout sampler for collecting experience
  |    |- subnetworks.py   # basic networks
  |
  |- trainers              # main model training script, builds all components + runs training loop and logging
  |
  |- utils                 # general and rl utilities, pytorch / visualization utilities etc
  |- train.py              # experiment launcher
  |- eval.py               # evaluation launcher
```

---

# Repository Structure

This section provides a comprehensive overview of the repository structure, describing each folder and file.

## Root Directory Files

- **`train.py`** - Main training script for baseline DEX and other RL algorithms (DDPG, SAC, AWAC, etc.)
- **`train_dex_blackdrops.py`** - Training script for DEX-BlackDROPS agent
- **`train_tissue_dex_blackdrops.py`** - Training script for tissue manipulation tasks with DEX-BlackDROPS
- **`eval.py`** - Evaluation script for trained models
- **`pretrain_metaworld.py`** - MetaWorld pre-training script for DEX-BlackDROPS-WhiteBox
- **`pretrain_surrol.py`** - SurRoL multi-task pre-training script
- **`dex_BD_WB_MW.py`** - Unified training pipeline for DEX-BlackDROPS-WhiteBox-MetaWorld
- **`alltrain_models.py`** - Batch training script for multiple models
- **`setup.py`** - Package setup file for DEX installation
- **`requirements.txt`** - Python package dependencies
- **`README.md`** - This file, project documentation
- **`WHITEBOX_REFACTORING_SUMMARY.md`** - Summary of WhiteBox refactoring changes
- **`view_training_logs.sh`** - Shell script to view training logs
- **`*.log`** - Training log files (pegtrain.log, whitebox_training.log, etc.)
- **`*.png`** - Comparison plots (compare_gauze.png, compare_needle.png, compare_pug.png)

## Core Package: `dex/`

The main DEX package containing all core functionality.

### `dex/agents/` - RL Agent Implementations

- **`base.py`** - Abstract base class for all RL agents
- **`ddpg.py`** - Deep Deterministic Policy Gradient implementation
- **`ddpgbc.py`** - DDPG with Behavioral Cloning
- **`dex.py`** - DEX (Demonstration-guided EXploration) baseline agent
- **`dex_blackdrops.py`** - DEX-BlackDROPS agent (DEX + uncertainty-based exploration)
- **`dex_blackdrops_whitebox.py`** - DEX-BlackDROPS-WhiteBox agent (full integration)
- **`sac.py`** - Soft Actor-Critic implementation
- **`awac.py`** - Advantage Weighted Actor-Critic
- **`amp.py`** - Adversarial Motion Priors
- **`col.py`** - Conservative Q-Learning
- **`sqil.py`** - Soft Q-Imitation Learning
- **`factory.py`** - Agent factory/registry for creating agent instances

### `dex/components/` - Reusable Infrastructure

- **`checkpointer.py`** - Model checkpoint saving and loading utilities
- **`logger.py`** - Logging infrastructure (WandB and CSV loggers)
- **`normalizer.py`** - Observation and goal normalization utilities

### `dex/configs/` - Configuration Files

- **`train.yaml`** - Base training configuration (training steps, evaluation frequency, device, etc.)
- **`eval.yaml`** - Evaluation configuration (checkpoint paths, evaluation episodes, etc.)
- **`agent/`** - Agent-specific hyperparameter configurations:
  - `dex.yaml` - DEX baseline hyperparameters
  - `dex_blackdrops.yaml` - DEX-BlackDROPS hyperparameters
  - `dex_blackdrops_whitebox.yaml` - DEX-BlackDROPS-WhiteBox hyperparameters
  - `ddpg.yaml`, `ddpgbc.yaml`, `sac.yaml`, `awac.yaml`, `amp.yaml`, `col.yaml`, `sqil.yaml` - Baseline algorithm configs

### `dex/modules/` - Architecture Components

- **`critics.py`** - Q-value network implementations (DoubleCritic, etc.)
- **`policies.py`** - Policy network implementations (DeterministicActor, etc.)
- **`distributions.py`** - Probability distribution utilities for density models
- **`replay_buffer.py`** - Hindsight Experience Replay (HER) buffer with future sampling
- **`samplers.py`** - Experience sampling strategies (HER sequence sampling)
- **`subnetworks.py`** - Neural network building blocks (MLP, etc.)

### `dex/trainers/` - Training Infrastructure

- **`base_trainer.py`** - Base trainer class with common training utilities
- **`rl_trainer.py`** - RL-specific trainer implementing the main training loop

### `dex/utils/` - Utility Functions

- **`general_utils.py`** - General utility functions (timers, seed setting, etc.)
- **`rl_utils.py`** - RL-specific utilities (buffer initialization, environment parameter extraction)
- **`mpi.py`** - MPI parallelization utilities
- **`vis_utils.py`** - Visualization utilities

### `dex/whitebox/` - WhiteBox Physics Module

- **`__init__.py`** - Package initialization
- **`kinematics_wrapper.py`** - Kinematics wrapper for physics-guided corrections
- **`physics_guidance.py`** - Physics guidance module for action corrections
- **`task_physics/`** - Task-specific physics implementations:
  - `base_task_physics.py` - Base class for task physics
  - `needle_pick_physics.py` - NeedlePick task physics constraints
  - `peg_transfer_physics.py` - PegTransfer task physics constraints
  - `tissue_manipulation_physics.py` - Tissue manipulation physics constraints

## `whitebox/` - WhiteBox Training Scripts

- **`train_dex_blackdrops_whitebox.py`** - Training script for DEX-BlackDROPS-WhiteBox
- **`dex_blackdrops_whitebox.yaml`** - WhiteBox-specific configuration
- **`README.md`** - WhiteBox module documentation
- **`dex_whitebox_module/`** - WhiteBox module implementation (similar to `dex/whitebox/`)

## `mw_rl/` - MetaWorld RL Integration

- **`train_mw_dex.py`** - Training script for DEX on MetaWorld tasks
- **`train_needle_dex.py`** - Fine-tuning script for SurRoL tasks with MetaWorld pre-trained weights
- **`pretrain_mw_dex.py`** - MetaWorld pre-training script
- **`trainer_mw_dex.py`** - MetaWorld-specific trainer implementation
- **`metaworld_adapter.py`** - Adapter for MetaWorld environments
- **`DEX_ARCHITECTURE.md`** - Architecture documentation for MetaWorld integration
- **`configs/mw_train.yaml`** - MetaWorld training configuration

## `metaworld_integration/` - MetaWorld Integration Package

- **`adapters/`**:
  - `metaworld_adapter.py` - MetaWorld environment adapter
  - `task_manager.py` - Task management for multi-task training
- **`configs/`**:
  - `metaworld_config.yaml` - MetaWorld benchmark configuration
  - `metaworld_pretrain.yaml` - Pre-training configuration
  - `metaworld_tasks.yaml` - Task definitions
- **`trainers/`**:
  - `metaworld_trainer.py` - MetaWorld-specific trainer
  - `multitask_trainer.py` - Multi-task training implementation
- **`utils/`**:
  - `task_config.py` - Task configuration utilities
  - `task_detector.py` - Task detection utilities
  - `weight_transfer.py` - Weight transfer utilities for pre-trained models

## `SurRoL/` - Surgical Robot Learning Environments

Submodule containing the SurRoL surgical robot simulation environments.

- **`surrol/`** - Main SurRoL package:
  - `data/` - Demonstration data generation scripts and demo files
  - Task implementations (NeedlePick, PegTransfer, GauzeRetrieve, etc.)
  - Environment configurations and assets
- **`setup.py`** - SurRoL package installation
- **`README.md`** - SurRoL documentation
- **`LICENSE`** - SurRoL license
- **`tests/`** - SurRoL test files

## `Plots/` - Visualization Scripts

- **`summary_statistics.py`** - Generate performance summary statistics plots
- **`summary_MW.py`** - MetaWorld performance summary plots
- **`compare_needle.py`** - NeedlePick task comparison plots
- **`compare_peg.py`** - PegTransfer task comparison plots
- **`compare_gauze.py`** - GauzeRetrieve task comparison plots
- **`compare_metaworld_*.py`** - MetaWorld comparison plots for each task
- **`comparison.py`** - General comparison plotting utilities
- **`critic_regularization.py`** - Critic regularization analysis plots
- **`relative_improvement.py`** - Relative improvement visualization
- **`*.png`** - Generated plot images (summary statistics, comparisons, etc.)

## `output_logs/` - Training Outputs

Directory containing all training logs, checkpoints, and evaluation results.

- **`NeedlePick/`** - NeedlePick task outputs:
  - `DEX/` - Baseline DEX results
  - `DEX_BD/` - DEX-BlackDROPS results
  - `DEX_BD_WB/` - DEX-BlackDROPS-WhiteBox results
  - `meta_dex/` - DEX-MetaWorld results
  - `metaworld/` - MetaWorld training results
  - Each subdirectory contains `seed{seed}/` folders with:
    - `train.csv` - Training metrics
    - `eval.csv` - Evaluation metrics
    - `model/` - Saved model checkpoints (`.pth` files)
- **`PegTransfer/`** - PegTransfer task outputs (same structure as NeedlePick)
- **`Gauzeretrieve/`** - GauzeRetrieve task outputs (same structure as NeedlePick)
- **`MetaWorld-MT10/`** - MetaWorld MT10 benchmark outputs

## `checkpoints/` - Model Checkpoints

- **`metaworld/MT10/`** - Pre-trained MetaWorld checkpoints (`.pth` files)

## `exp_local/` - Local Experiment Results

Hydra-generated experiment outputs organized by task and agent:
- **`NeedlePick-v0/`**, **`PegTransfer-v0/`**, **`GauzeRetrieve-v0/`** - Task-specific results
- Each contains subdirectories for different agents (DEX, DEX-BlackDROPS, etc.)

## `configs/` - Additional Configurations

- **`agent/dex_blackdrops_whitebox.yaml`** - Additional WhiteBox configuration

## `metaworld/` - Legacy MetaWorld Adapter

- **`adapters/metaworld_adapter.py`** - Legacy MetaWorld adapter (use `metaworld_integration/` instead)

## `docs/` - Documentation (Excluded from Repository)

- **`ARCHITECTURE_COMPARISON.md`** - Architecture comparison documentation
- **`DEX_BD_WB_INTEGRATION.md`** - DEX-BlackDROPS-WhiteBox integration guide
- **`DIAGRAM_VERIFICATION.md`** - Diagram verification documentation
- **`EXPERIMENTAL_ANALYSIS.md`** - Experimental analysis and results
- **`resources/`** - Documentation resources (images, diagrams)

**Note**: The `docs/` folder is excluded from the repository via `.gitignore`.

## `dex.egg-info/` - Package Metadata

Python package installation metadata (generated by `pip install -e .`)

## File Naming Conventions

- **Training scripts**: `train_*.py` or `*_train.py`
- **Evaluation scripts**: `eval.py` or `*_eval.py`
- **Configuration files**: `*.yaml`
- **Log files**: `*.log` or `*.csv`
- **Checkpoints**: `*.pth` (PyTorch model files)
- **Plots**: `*.png`

## Important Paths

- **Demonstration data**: `SurRoL/surrol/data/demo/`
- **Training outputs**: `output_logs/<Task>/<Agent>/seed<seed>/`
- **Model checkpoints**: `output_logs/<Task>/<Agent>/seed<seed>/model/`
- **Pre-trained weights**: `checkpoints/metaworld/MT10/`
- **Configuration files**: `dex/configs/` and `dex/configs/agent/`

Original Repo link - https://github.com/med-air/DEX
Baseline research paper - https://www.semanticscholar.org/paper/Demonstration-Guided-Reinforcement-Learning-with-of-Huang-Chen/03c7f9a6b743eb1c9127b8d4552147b2b1a0c1e1
