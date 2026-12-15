# Deep Reinforcement Learning, Agentic Reasoning, and HEP

An executable learning repository covering reinforcement learning fundamentals, deep RL, RLHF/PPO, and RLVR/GRPO for reasoning and high-energy-physics tasks. The material is organized as Jupyter notebooks with worked examples, mathematical derivations, visualizations, and runnable experiments.

## Learning Tracks

### 1. Introduction to Reinforcement Learning

The `Introduction_to_RL/` notebooks develop the core ideas from Sutton and Barto's reinforcement learning framework:

- Multi-armed bandits: greedy, epsilon-greedy, optimistic initialization, and UCB
- Finite MDPs and Bellman equations
- Dynamic programming: policy evaluation, policy iteration, and value iteration
- Monte Carlo prediction and control
- Temporal-difference learning: TD(0), SARSA, Q-learning, and Expected SARSA
- Deep Q-Networks with replay memory, target networks, CartPole, and inventory examples
- Double DQN and model checkpointing

These notebooks are primarily CPU-friendly and emphasize small, interpretable environments.

### 2. Reasoning Models with RL

The `Reasoning_LLM_with_RL/` notebooks move from text generation and evaluation to inference-time scaling and reinforcement learning for language-model reasoning:

- Pre-trained Qwen3 text generation and KV caching
- Mathematical answer extraction and verification
- MATH-500-style evaluation
- Temperature, top-p, self-consistency, and iterative self-refinement
- Group Relative Policy Optimization (GRPO) with verifiable rewards
- PPO for RLHF from a reward model and human preference data
- Clipped policy ratios, KL regularization, entropy, and format rewards

Several examples in this track target NVIDIA CUDA GPUs and large model/data caches. CPU execution is possible for selected toy and smoke sections, but training and full evaluation may be slow or memory-intensive.

## Repository Map

| Path | Purpose |
| --- | --- |
| `Introduction_to_RL/chapter2_multi_armed_bandits_complete.ipynb` | Bandit algorithms and experimental comparisons |
| `Introduction_to_RL/chapter3_finite_mdps_bellman_optimal_policy.ipynb` | Finite MDPs, returns, value functions, and Bellman equations |
| `Introduction_to_RL/chapter4_dynamic_programming.ipynb` | Policy evaluation, policy iteration, value iteration, and GPI |
| `Introduction_to_RL/chapter5_monte_carlo_methods.ipynb` | Monte Carlo prediction and on/off-policy control |
| `Introduction_to_RL/chapter6_temporal_difference_learning.ipynb` | TD, SARSA, Q-learning, and Double Q-learning |
| `Introduction_to_RL/reinforcement_q_learning.ipynb` | Introductory PyTorch DQN tutorial |
| `Introduction_to_RL/Deep_Q_network.ipynb` | From-scratch DQN, replay, target networks, and environments |
| `Reasoning_LLM_with_RL/ch02_pretrained_LLM.ipynb` | Pre-trained model loading and text generation |
| `Reasoning_LLM_with_RL/ch03_evaluation.ipynb` | Verifiers, answer normalization, grading, and evaluation |
| `Reasoning_LLM_with_RL/ch04_inference_scaling1.ipynb` | Chain-of-thought prompting, temperature, top-p, and consistency |
| `Reasoning_LLM_with_RL/ch05_inference_scaling1.ipynb` | Rule-based scoring and iterative self-refinement |
| `Reasoning_LLM_with_RL/ch06_RLVR.ipynb` | GRPO training on verifiable math rewards |
| `Reasoning_LLM_with_RL/ch07_RLVR_advance.ipynb` | GRPO metrics, clipping, KL, format rewards, and stabilization |
| `Reasoning_LLM_with_RL/RLHF_PPO_From_Scratch.ipynb` | Independent from-scratch RLHF/PPO laboratory |
| `Reasoning_LLM_with_RL/RLVR_GRPO_From_Scratch.ipynb` | Independent GRPO laboratory for a physics-reasoning verifier |
| `Reasoning_LLM_with_RL/pyproject.toml` | Dependency manifest for the companion reasoning-model environment |
| `Reasoning_LLM_with_RL/uv.lock` | Locked dependency versions for the companion environment |

## Getting Started

### Basic RL and tabular notebooks

Python 3.10 or newer is sufficient for most introductory examples. A CPU-only environment is enough for Chapters 2–6 and the tabular, gridworld, and bandit experiments.

```bash
git clone https://github.com/mghasemi19/DeepRL-Agentic-RAG-and-HEP.git
cd DeepRL-Agentic-RAG-and-HEP

python -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install jupyterlab numpy matplotlib torch
python -m pip install "gymnasium[classic-control]"
python -m jupyterlab
```

Open a notebook from `Introduction_to_RL/` and run the cells in order. On Windows, activate the environment with `.venv\Scripts\activate`.

### Reasoning-model notebooks

The `ch02`–`ch07` notebooks use the `reasoning_from_scratch` package and supporting Qwen3 implementation from the accompanying source repository:

- [Sebastian Raschka's `reasoning-from-scratch` repository](https://github.com/rasbt/reasoning-from-scratch)
- [Book and source information](https://mng.bz/lZ5B)

This repository does not contain the `reasoning_from_scratch` package source itself, and the standalone notebook files should not be assumed to run as-is unless that companion package is installed. Follow the setup instructions in the companion repository, then install Jupyter and launch the notebooks from this repository:

```bash
python -m pip install jupyterlab ipykernel
python -m ipykernel install --user --name reasoning-rl
python -m jupyterlab
```

Select the kernel created for the companion environment when opening notebooks in `Reasoning_LLM_with_RL/`.

## Hardware and Compute Guidance

| Workload | Recommended environment |
| --- | --- |
| Bandits, MDPs, dynamic programming, MC, TD | CPU |
| Gridworld and small DQN experiments | CPU or GPU |
| CartPole DQN | CPU or CUDA GPU |
| Qwen3 inference and MATH evaluation | CUDA, MPS, or CPU; GPU is strongly recommended |
| GRPO/RLVR training | NVIDIA CUDA GPU; example targets include an RTX 4090 or comparable |
| PPO/RLHF training | CUDA GPU, preferably 24 GB VRAM or more |

Model weights, datasets, checkpoints, caches, and generated training logs can require several gigabytes of storage. The notebooks use external Hugging Face or GitHub resources for some assets and will download data on first use.

## Standalone Experiments

The PPO and physics/HEP GRPO notebooks are standalone teaching labs.

- `RLHF_PPO_From_Scratch.ipynb` demonstrates reward-model learning, rollouts, GAE, a clipped PPO objective, and held-out evaluation.
- `RLVR_GRPO_From_Scratch.ipynb` uses synthetic quantitative physics prompts and deterministic numerical verification to implement GRPO without a reward model or critic.

Use Python 3.11 and an isolated environment for these labs. Their setup cells document the CUDA PyTorch wheel and pinned packages. The PPO notebook includes a CUDA-oriented setup using CUDA 12.4; native Windows users should activate the environment and select the notebook kernel explicitly. The GRPO notebook marks GPU-only sections and can be started with its smoke configuration on CPU-compatible toy sections.

No API key or paid service is required for the public model and dataset resources described in the notebooks.

## Reproducibility Notes

- Run notebooks from top to bottom unless a section explicitly instructs you to restart the kernel.
- GPU execution, MPS execution, and CPU execution can produce small numerical differences.
- Full model evaluation and training runs are resource-intensive; use the smoke or reduced configurations first.
- Checkpoint, model, dataset, plot, log, and temporary files are intentionally ignored inside `Reasoning_LLM_with_RL/`.
- The RLVR/HEP experiment is a controlled educational prototype, not a claim of specialist scientific competence or broad physical accuracy.

## License

This repository is licensed under the [Apache License 2.0](LICENSE). Several reasoning-model notebooks and the dependency manifest preserve attribution to the companion *Build a Reasoning Model (From Scratch)* source and its Apache-licensed implementation.
