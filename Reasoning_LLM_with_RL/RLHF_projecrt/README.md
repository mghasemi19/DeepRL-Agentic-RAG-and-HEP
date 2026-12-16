# RLHF for a small reasoning model

Train a reward model from human comparisons, use PPO to tune Qwen3-0.6B, and compare the resulting policy with the starting checkpoint on held-out math questions. The project is designed for one RTX 4090 and splits the reward training, PPO, and evaluation stages into ordinary Python modules.

## What you will build

| Stage | Data | Result |
|---|---|---|
| Reward model | Human-ranked pairs from Anthropic HH helpful-base. You can add your own math rankings. | A scalar model that learns to score preferred responses higher. |
| PPO | Questions from GSM8K train. Qwen samples fresh responses and the frozen reward model scores them. | A policy adapter trained with PPO, a value head, and a penalty for drifting from the starting policy. |
| Evaluation | Separate GSM8K test questions. | Paired before/after responses, exact match, answer parse rate, and response length. |

This follows the reward modeling and reinforcement learning stages of [InstructGPT](https://arxiv.org/abs/2203.02155). The supervised starting point is an existing [post-trained Qwen3-0.6B checkpoint](https://huggingface.co/Qwen/Qwen3-0.6B). During PPO, the only task reward comes from the preference model. GSM8K reference answers are used by the evaluator. Since HH helpful-base contains general conversation preferences, the reward can favor a plausible explanation even when its arithmetic is wrong.

## Run on Windows

Use Python 3.11–3.13 and a CUDA build of PyTorch. From this folder in PowerShell:

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install -e .
& $py -c "import torch; print(torch.__version__, torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
& $py -m rlhf.cli run --device cuda --config configs/smoke.json --run-dir runs/smoke
```

The [PyTorch Windows wheel instructions](https://pytorch.org/get-started/previous-versions/) list other CUDA versions. If you already have PyTorch and Transformers in another environment, you can run without installing this package by setting `$env:PYTHONPATH = (Resolve-Path .\src).Path` and using that environment's Python. The model loads from the standard Hugging Face cache when the pinned revision is already present. The datasets are downloaded to `data/cache/` on first use and reused on later runs.

The **smoke** profile uses 24 preference pairs, 2 PPO updates, 2 responses per update, and 4 evaluation questions. It caps PPO rollouts at 32 new tokens and allows 256 new tokens during evaluation. This run checks the pipeline. For a larger first experiment, use the **pilot** profile with 768 pairs, 30 PPO updates, 4 responses per update, up to 192 tokens per rollout, and 64 held-out questions.

```powershell
& $py -m rlhf.cli run --device cuda --config configs/pilot.json --run-dir runs/pilot
```

Each run directory is created once. Use a fresh directory for a new experiment. To stop between stages, replace `run` with `reward`, then run `ppo`, then `evaluate` with the same config and run directory. Checkpoints contain the LoRA weights and the relevant scalar head. They are intended for loading and evaluation. Optimizer state is omitted, so they cannot resume the exact training trajectory.

The included [RTX 4090 smoke run](runs/smoke-rtx4090/evaluation_summary.json) used public HH and GSM8K data. The reward model ranked 8 of 12 held-out HH pairs correctly. Both policies answered 1 of 4 evaluation questions correctly and produced 3 parseable answers. Treat these numbers as a record that the pipeline ran. The sample is too small to estimate training gains.

## Add your own feedback

Human math preferences make the reward more relevant to the reasoning task. Generate a review sheet from **GSM8K train**:

```powershell
& $py -m rlhf.cli review --device cuda --config configs/pilot.json --review-count 30 --review-file data/math_review.csv
```

Read A and B, work out the problem, and enter `A`, `B`, or `tie` in the preference column. Prefer correct arithmetic and a clear explanation over confident wording. Skip unusable pairs. Then run the same pipeline with the added labels:

```powershell
& $py -m rlhf.cli run --device cuda --config configs/pilot.json --run-dir runs/pilot-human --labels data/math_review.csv
```

Blank and tied rows are skipped. The code only accepts IDs from GSM8K train and reconstructs the prompt from the official data. A few personal labels teach the workflow. Compare several runs or collect more feedback before drawing conclusions about alignment.

## Where to start reading

- [The walkthrough](docs/walkthrough.md) follows one human preference and one PPO update with numbers.
- `src/rlhf/data.py` prepares preference pairs and math prompts.
- `src/rlhf/reward.py` trains and validates the reward model.
- `src/rlhf/model.py` shows how token log probabilities, LoRA, and the reference policy work.
- `src/rlhf/ppo.py` collects rollouts, computes GAE, and updates the policy.
- `src/rlhf/report.py` compares the two policies on the same held-out questions.

In the run directory, inspect `reward_metrics.jsonl`, `ppo_metrics.jsonl`, `evaluation.jsonl`, and `evaluation_summary.json`. Read the generated responses alongside the numbers. The evaluator counts a strict numeric match on the requested `Final answer:` line, so the parse rate helps distinguish answer formatting failures from arithmetic errors. A higher learned reward without higher exact match can indicate that the policy is learning what the reward model likes.

## Sources

- [Ouyang et al., InstructGPT](https://arxiv.org/abs/2203.02155) for demonstrations, pairwise rewards, and KL regularized policy training.
- [Schulman et al., PPO](https://arxiv.org/abs/1707.06347) for the clipped objective and multiple updates per rollout.
- [Anthropic HH-RLHF](https://huggingface.co/datasets/Anthropic/hh-rlhf) for real human preference pairs.
- [OpenAI GSM8K](https://github.com/openai/grade-school-math) for math prompts and answer evaluation.
- [Hugging Face TRL PPO documentation](https://huggingface.co/docs/trl/main/en/ppo_trainer) for a library implementation and its metrics.
