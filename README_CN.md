# Prismatic World Model

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Paper](https://img.shields.io/badge/arXiv-2512.08411-b31b1b.svg)](https://arxiv.org/abs/2512.08411)

**Prismatic World Model: Learning Compositional Dynamics for Planning in Hybrid Systems**

[[English](README.md)] [[论文](https://arxiv.org/abs/2512.08411)]

PRISM-WM 是一个面向混合系统的基于模型强化学习框架。它通过 Mixture-of-Experts 世界模型学习可组合的局部动力学表示，用于接触丰富、模式切换和局部动力学差异明显的系统规划与控制。

## 方法概览

混合机器人系统通常同时包含平滑运动、接触、碰撞和模式切换。单一整体动力学模型容易平滑掉这些局部结构，而 PRISM-WM 通过专家组合显式建模不同动力学区域。

[![Pipeline](assets/pipeline.png)](assets/pipeline.pdf)

本仓库支持三类实验环境：

- **DMControl**：DeepMind Control Suite 任务。
- **DiffRL / dFlex**：通过 PWM 后端接入的可微物理任务。
- **HumanoidBench**：类人机器人运动与操作 benchmark。

## 任务画廊

[![Task Gallery](assets/task_gallery.png)](assets/Task_Gallery.pdf)

## 安装

创建主 Python 环境并安装分阶段依赖：

```bash
conda create -n prismatic_unified python=3.11 -y
conda activate prismatic_unified
pip install -r requirements/base.txt
pip install -r requirements/humanoidbench.txt
pip install -e .
```

使用 PWM 后端训练 DiffRL / dFlex 任务时，额外安装：

```bash
pip install -r requirements/diffrl.txt
```

`env/` 中提供了可参考的 conda 环境文件：

- `env/unified.yml`
- `env/dmcontrol.yml`
- `env/diffrl.yml`
- `env/humanoidbench.yml`

相关 benchmark 依赖建议从官方仓库安装：

- [DMControl](https://github.com/google-deepmind/dm_control)
- [HumanoidBench](https://github.com/carlosferrazza/humanoid-bench)
- [PWM](https://github.com/imgeorgiev/PWM)

本仓库中的 HumanoidBench 依赖以 `jax[cuda12]==0.4.28` 为版本锚点。

如果需要使用本地可编辑的 HumanoidBench 代码，可以设置：

```bash
export HUMANOID_BENCH_SRC=/path/to/Humanoid-bench
```

## 训练

以下命令均启用组合式 MoE 世界模型。

### DMControl

```bash
bash scripts/train_dmcontrol.sh \
  task=walker-walk \
  model_size=5 \
  use_moe=true \
  seed=1 \
  disable_wandb=true
```

主入口：`core/train.py`。

### DiffRL / dFlex

```bash
bash scripts/train_diffrl.sh \
  env=dflex_ant \
  alg=pwm \
  general.pretrain=null \
  general.checkpoint=null \
  alg.world_model_config.use_moe=true
```

主转发入口：`core/train_dflex.py`。

PWM 后端入口：`backends/pwm/scripts/train_dflex.py`。

直接运行后端脚本时，需要设置：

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

主入口：`core/train.py`。

## 仓库结构

```text
./
├── core/                 # PRISM-WM 主训练代码
├── backends/
│   └── pwm/              # DiffRL / dFlex 后端
├── requirements/         # 按环境划分的 pip 依赖
├── env/                  # conda 环境参考文件
├── scripts/              # 训练启动脚本
├── config/               # 配置说明
├── docs/                 # 文档说明
├── assets/               # README 引用图示
└── legacy/               # 旧路径兼容 wrapper
```

## 引用

如果本仓库对你的研究有帮助，请引用：

```bibtex
@article{li2025prismatic,
  title={Prismatic World Model: Learning Compositional Dynamics for Planning in Hybrid Systems},
  author={Li, Mingwei and Zhang, Xiaoyuan and Yang, Chengwei and Zheng, Zilong and Yang, Yaodong},
  journal={arXiv preprint arXiv:2512.08411},
  year={2025}
}
```

## 致谢

本仓库受益于模型强化学习、可微仿真和类人机器人 benchmark 社区的开源工作。感谢 DMControl、PWM / DiffRL、dFlex 与 HumanoidBench 的维护者。
