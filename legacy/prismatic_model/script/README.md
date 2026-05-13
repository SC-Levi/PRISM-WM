# Scripts Directory

This directory contains all the shell scripts for the Prismatic model project.

## Training Scripts

### `run_boya.sh`
- **Purpose**: Batch training script for humanoid tasks with automatic checkpoint detection
- **Features**: 
  - Automatically detects existing seeds from logs directory
  - GPU assignment based on seed rotation
  - Automatic checkpoint step extraction and force_step setting
  - Supports both MoE and non-MoE modes
- **Usage**: `bash script/run_boya.sh`

### `run_humanoid.sh`
- **Purpose**: Single GPU parallel training for multiple seed MoE tasks
- **Features**:
  - Trains with seeds 37 and 42
  - Only uses MoE mode (use_moe=true)
  - Reads checkpoints from external path
  - Single GPU sequential execution (GPU0)
- **Usage**: `bash script/run_humanoid.sh`

### `run_maniskill.sh`
- **Purpose**: Training script for ManiSkill2 tasks
- **Features**:
  - Supports multiple ManiSkill2 tasks
  - MoE and non-MoE configurations
  - Parallel process launching
- **Usage**: `bash script/run_maniskill.sh`

### `run_myo.sh`
- **Purpose**: Training script for MyoSuite tasks
- **Features**:
  - Multiple MyoSuite task configurations
  - MoE and non-MoE modes
  - Parallel execution
- **Usage**: `bash script/run_myo.sh`

### `ok.sh`
- **Purpose**: SLURM batch script for large-scale training
- **Features**:
  - SLURM job configuration for 8×3090 GPUs
  - Queue-based GPU management
  - Baseline (tdmpc2) and MoE-4 training
  - Checkpoint-based training with force_step
- **Usage**: `sbatch script/ok.sh`

## Dataset Scripts

### `download_mt30.sh`
- **Purpose**: Download MT30 dataset
- **Usage**: `bash script/download_mt30.sh`

### `download_mt80.sh`
- **Purpose**: Download MT80 dataset
- **Usage**: `bash script/download_mt80.sh`

## Path Configuration

All scripts have been updated to use relative paths:
- Scripts are located in `script/` directory
- Training commands execute from `prismatic/` directory
- Logs are saved to `prismatic/logs/`
- Checkpoints are read from configured paths

## Environment Requirements

- Conda environment: `human` or `tdmpc2`
- Python packages: See requirements.txt
- GPU: CUDA-compatible GPUs
- Proxy settings: Configured for internal network access

## Notes

- All scripts have been updated to remove Chinese comments
- Memory monitoring and gating history functionality has been removed
- Paths have been updated to work from the script directory
- Scripts use `cd` commands to ensure correct working directory
