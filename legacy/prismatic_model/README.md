# Prismatic World Model: Decomposing and Composing Dynamics in Model-Based Reinforcement Learning

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://python.org)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

## Overview
Modern latent‑world modelling is a key driver of sample‑efficient reinforcement learning, yet most prior work relies on a **single, monolithic neural network**—a *one‑size‑fits‑all* architecture that is ill‑suited for the rich, hybrid and highly non‑smooth dynamics of contact‑rich robots.  
Legged‑robot base dynamics alone comprise dozens of discrete contact modes and millisecond‑scale impacts that quickly over‑smooth a continuous global model, throttling both expressiveness and generalisation.

![image](figure/pipeline.png)

**Prismatic** introduces a *paradigm shift* from such monolithic modelling to **compositional reasoning**:  
> Real‑world dynamics can be expressed as the *composition of simpler, learnable base‑dynamics primitives*.

To instantiate this idea, we propose the **Prismatic World Model (PRISM‑WM)**—a Mixture‑of‑Experts (MoE) world‑model in which  
* a *committee* of experts each specialises in one locally smooth fragment, and  
* a gating network dynamically **decomposes‑and‑recomposes** those fragments to reconstruct the full dynamics on‑the‑fly.  

An optional orthogonality regulariser encourages expert diversity, further boosting expressiveness.  
Across high‑dimensional humanoid domains and diverse multi‑task suites, PRISM‑WM yields **substantial gains in sample efficiency, asymptotic return, and negative‑transfer resistance**, establishing itself as a strong foundation for next‑generation model‑based agents.

---

## 🌟 Features

### Core Capabilities
- **Mixture of Experts (MoE)**: Dynamic expert specialization with intelligent gating mechanisms
- **Multi-Task Learning**: Support for diverse robotic control tasks including locomotion and manipulation
- **State & Pixel Observations**: Flexible observation space support for various environments


## 🏗️ Architecture


```
Prismatic Framework
├── PrismaticModel  (main agent)
│   ├── World Model
│   │   ├── Encoder
│   │   └── Dynamics / Reward  ← Mixture‑of‑Experts (4 experts + gating)
│   ├── Policy Network   (actor)
│   └── Value Networks   (critics, 5 Q‑functions)
└── Training Infrastructure
    ├── Trainers            (online & offline)
    ├── Multi‑task Scheduler
    └── Checkpoint / Resume System

```

## 🚀 Quick Start

### Installation

```bash
# Create and activate conda environment
conda create -n prismatic python=3.11
conda activate prismatic

# Install dependencies
pip install -r requirements.txt

# Install the package in development mode
pip install -e .
```

### Environment Setup

For **Humanoid Environments**:
```bash
# Install HumanoidBench
cd ..  # Go to parent directory
pip install -e .
```

For **MuJoCo Environments**:
```bash
# Install MuJoCo dependencies
pip install mujoco>=2.3.0
pip install dm-control
```


## 📖 Usage

### PRISIM-TDMPC Training

Train on a single humanoid task:
```bash
cd prismatic
python train.py task=humanoid_h1hand-reach-v0 use_moe=true seed=1
```

### PRISM-PWM Training

**Note**: All dependencies including dflex are included in requirements.txt. You can pretrain one yourself using the [data](https://huggingface.co/imgeorgiev/pwm/tree/main/dflex/data):

Train with PWM (Physics World Model) on dflex environments:

Enable MoE in PWM training:
```bash
python train_dflex.py env=dflex_ant alg=pwm general.pretrain=path/to/model pretrain_steps=XX alg.world_model_config.use_moe=true
```

To recreate results from the original paper:

| Task | Pretrain gradient steps |
| -- | -- |
| Hopper | 50_000 |
| Ant | 100_000 |
| Anymal | 100_000 |
| Humanoid | 200_000 | 
| SNU Humanoid | 200_000 |

### Multi-Task Training Script

Run comprehensive experiments with the provided script:
```bash
# Navigate to project root
cd ..
./run_humanoid.sh
```

This script will:
- Train on 4 humanoid tasks: `maze`, `pole`, `slide`, `run`
- Enable MoE architecture (`use_moe=true`)
- Automatically detect and resume from checkpoints
- Save results to structured log directories

### Configuration

Key configuration parameters in `config.yaml`:

```yaml
# MoE Settings
use_moe: true              # Enable Mixture of Experts
n_experts: 4               # Number of expert networks
use_orthogonal: true       # Orthogonal expert initialization

# MoE Dynamics
moe_tau_init: 1.8         # Initial gating temperature
moe_tau_min: 0.5          # Minimum temperature
moe_tau_max: 2.0          # Maximum temperature
moe_beta: 0.02            # Temperature adaptation rate
moe_lb_alpha: 0.03        # Load balancing coefficient

```

### Evaluation

Evaluate a trained model:
```bash
python evaluate.py \
    checkpoint=logs/humanoid_h1hand-reach-v0/1/4o/step_1000000.pt \
    task=humanoid_h1hand-reach-v0 \
    eval_episodes=10
```

### Multi‑Environment Support

Prismatic currently ships with wrappers for four public suites:

| Suite            | Prefix / Pattern                                 | Notes                                           |
|------------------|--------------------------------------------------|-------------------------------------------------|
| **DiffRL**       | `dflex_ant|anymal|hopper|humanoid|snu_humanoid`  | Contact‑rich GPU simulator (dFlex)              |
| **DMControl MT‑30** | `mt30`                                        | 30 MuJoCo tasks; official multi‑task benchmark  |
| **HumanoidBench**  | `humanoid_h1hand-run|maze|pole|slide-v0`       | High‑fidelity Unitree H1 + Shadow‑Hand hybrid   |
| **MyoSuite** (optional) | `myo-{task}`                              | Muscle‑based manipulation & locomotion          |

---

## 📊 Experiments & Results

### Benchmark Tasks

| Category        | Environment ID (example)                 | Description / Key Difficulty                    |
|-----------------|------------------------------------------|-------------------------------------------------|
| **Locomotion**  | `dflex_ant`                        | 8‑DOF Ant sprinting with contact impulses       |
|                 | `anymal`                    | Dynamic quadruped trotting                      |
|                 | `walker-run`                   | DMControl MT‑30 locomotion baseline             |
|                 | `humanoid_h1hand-run-v0`                 | High‑speed HumanoidBench running                |
| **Manipulation**| `finger-spin`                  | MT‑30 finger spin; 3‑DOF, high velocity         |
|                 | `reacher-hard`                 | MT‑30 hard reach with sparse reward             |
| **Navigation**  | `humanoid_h1hand-maze-v0`                | Maze navigation with obstacles (HumanoidBench)  |
| **Balance**     | `humanoid_h1hand-pole-v0`                | Dynamic pole balancing (HumanoidBench)          |
| **Hybrid**      | `humanoid-stand`               | MT‑30 hybrid control (locomotion + balance)     |
| **High‑DOF**    | `snu_humanoid`              | 152‑muscle SNU humanoid, high dimensionality    |
| **Contact‑Rich**| `hopper-hop`                     | Single‑leg hopper with impulsive ground contact |
| **Multi‑task**  | ***All 30 MT‑30 tasks simultaneously***  | Joint training benchmark for generalisation     |

> **Note** The exact Gym registration strings may differ in your codebase; replace the examples above with the actual IDs you use when launching `train.py`.

## 🛠️ Development

### Project Structure

```
prismatic_model/
├── prismatic/                 # Main source code
│   ├── Prismatic_model.py    # Core agent implementation
│   ├── train.py              # PRISM-TDMPC training script
│   ├── train_dflex.py        # PRISM-PWM   training script
│   ├── evaluate.py           # Evaluation utilities
│   ├── common/               # Shared utilities
│   │   ├── world_model.py    # World model components
│   │   └──  layers.py         # MoE layer implementations
│   ├── external/             # External frameworks
│   │   └── PWM/             # PWM (Physics World Model)
│   │       ├── src/pwm/     # PWM source code
│   │       └── scripts/     # PWM training scripts
│   ├── trainer/              # Training algorithms
│   ├── envs/                 # Environment wrappers
│   └── configs/              # Configuration files
├── run_humanoid.sh          # Experiment runner
├── setup.py                 # Package configuration
├── requirements.txt         # Python dependencies
└── README.md               # This file

Note: All dependencies including dflex are included in requirements.txt.
```


## 📚 Citation

If you use Prismatic in your research, please cite:

```bibtex
@article{prismatic2025,
  title={Prismatic World Model: Decomposing and Composing Dynamics in Model-Based Reinforcement Learning},
  author={Your Team},
  journal={AAAI 2026},
  year={2025}
}
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🤝 Acknowledgments

- Built upon [TD-MPC2](https://www.tdmpc2.com) by Nicklas Hansen et al.
- Integrates with [HumanoidBench](https://sferrazza.cc/humanoidbench_site/) environments
- MoE implementation inspired by modern transformer architectures

**Happy Learning! 🚀**
