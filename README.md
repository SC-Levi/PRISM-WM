# Prismatic World Model

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Paper](https://img.shields.io/badge/arXiv-2512.08411-b31b1b.svg)](https://arxiv.org/abs/2512.08411)

Official implementation of **"Prismatic World Model: Learning Compositional Dynamics for Planning in Hybrid Systems"**

[[中文说明](README_CN.md)] [[Paper](https://arxiv.org/abs/2512.08411)]

PRISM-WM is a model-based reinforcement learning framework for learning compositional dynamics in hybrid systems. It uses a Mixture-of-Experts world model to decompose contact-rich, switching, and locally heterogeneous dynamics into reusable local components for planning and control.

## Overview

Hybrid robotic systems often mix smooth motion, contacts, impacts, and mode switches. A single monolithic dynamics model can blur these local regimes, while PRISM-WM explicitly models them through expert composition.

[![Pipeline](assets/pipeline.png)](assets/pipeline.pdf)

The repository supports experiments on three environment families:

- **DMControl**: DeepMind Control Suite tasks.
- **DiffRL / dFlex**: differentiable physics tasks through the PWM backend.
- **HumanoidBench**: humanoid locomotion and manipulation benchmarks.

## Task Gallery

[![Task Gallery](assets/task_gallery.png)](assets/Task_Gallery.pdf)

## Installation

Create the main Python environment and install the staged requirements:

```bash
conda create -n prismatic_unified python=3.11 -y
conda activate prismatic_unified
pip install -r requirements/base.txt
pip install -r requirements/humanoidbench.txt
pip install -e .
```

Install DiffRL / dFlex dependencies separately when using the PWM backend:

```bash
pip install -r requirements/diffrl.txt
```

The conda specifications in `env/` are provided as reference environments:

- `env/unified.yml`
- `env/dmcontrol.yml`
- `env/diffrl.yml`
- `env/humanoidbench.yml`

Benchmark dependencies should be installed from their official sources when needed:

- [DMControl](https://github.com/google-deepmind/dm_control)
- [HumanoidBench](https://github.com/carlosferrazza/humanoid-bench)
- [PWM](https://github.com/imgeorgiev/PWM)

The HumanoidBench requirements in this repository are pinned around `jax[cuda12]==0.4.28`.

For a local editable HumanoidBench checkout, set:

```bash
export HUMANOID_BENCH_SRC=/path/to/Humanoid-bench
```

## Training

All commands below enable the compositional MoE world model.

### DMControl

```bash
bash scripts/train_dmcontrol.sh \
  task=walker-walk \
  model_size=5 \
  use_moe=true \
  seed=1 \
  disable_wandb=true
```

Canonical entrypoint: `core/train.py`.

### DiffRL / dFlex

```bash
bash scripts/train_diffrl.sh \
  env=dflex_ant \
  alg=pwm \
  general.pretrain=null \
  general.checkpoint=null \
  alg.world_model_config.use_moe=true
```

Canonical forwarding entrypoint: `core/train_dflex.py`.

PWM backend entrypoint: `backends/pwm/scripts/train_dflex.py`.

When running the backend script directly, set:

```bash
export PYTHONPATH=backends/pwm/src:$PYTHONPATH
```

### HumanoidBench

```bash
bash scripts/train_humanoidbench.sh \
  task=humanoid_h1hand-maze-v0 \
  model_size=5 \
  use_moe=true \
  seed=37
```

Canonical entrypoint: `core/train.py`.

## Repository Layout

```text
./
├── core/                 # canonical PRISM-WM training code
├── backends/
│   └── pwm/              # DiffRL / dFlex backend
├── requirements/         # pip requirements by suite
├── env/                  # conda environment references
├── scripts/              # training launchers
├── config/               # configuration notes
├── docs/                 # documentation notes
├── assets/               # figures used by the README
└── legacy/               # compatibility wrappers for older paths
```

## Citation

If you find this repository useful, please cite:

```bibtex
@article{li2025prismatic,
  title={Prismatic World Model: Learning Compositional Dynamics for Planning in Hybrid Systems},
  author={Li, Mingwei and Zhang, Xiaoyuan and Yang, Chengwei and Zheng, Zilong and Yang, Yaodong},
  journal={arXiv preprint arXiv:2512.08411},
  year={2025}
}
```

## Acknowledgements

This codebase builds on ideas and infrastructure from model-based reinforcement learning, differentiable simulation, and humanoid benchmark communities. We thank the maintainers of DMControl, PWM / DiffRL, dFlex, and HumanoidBench for their open-source contributions.
