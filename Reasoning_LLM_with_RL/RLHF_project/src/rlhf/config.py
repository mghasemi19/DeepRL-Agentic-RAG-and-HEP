"""Run settings and hardware setup."""

import json
import random
from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass(frozen=True)
class Config:
    seed: int = 42
    reward_pairs: int = 24
    validation_pairs: int = 12
    reward_epochs: int = 1
    reward_lr: float = 1e-4
    ppo_updates: int = 2
    rollouts: int = 2
    ppo_epochs: int = 2
    max_prompt_tokens: int = 256
    max_pair_tokens: int = 384
    response_tokens: int = 32
    eval_response_tokens: int = 256
    eval_examples: int = 4
    actor_lr: float = 1e-5
    critic_lr: float = 1e-4
    kl_coef: float = 0.05
    clip: float = 0.2
    value_coef: float = 0.5
    gamma: float = 1.0
    gae_lambda: float = 0.95

    @classmethod
    def from_file(cls, path: Path):
        cfg = cls(**json.loads(path.read_text(encoding="utf-8")))
        for name in (
            "reward_pairs",
            "validation_pairs",
            "reward_epochs",
            "ppo_updates",
            "rollouts",
            "ppo_epochs",
            "max_prompt_tokens",
            "max_pair_tokens",
            "response_tokens",
            "eval_examples",
            "eval_response_tokens",
            "reward_lr",
            "actor_lr",
            "critic_lr",
        ):
            if getattr(cfg, name) <= 0:
                raise ValueError(f"{name} must be positive.")
        if not (0 <= cfg.gamma <= 1 and 0 <= cfg.gae_lambda <= 1 and 0 < cfg.clip < 1):
            raise ValueError(
                "Require gamma and gae_lambda in [0, 1] and clip in (0, 1)."
            )
        if cfg.kl_coef < 0 or cfg.value_coef < 0:
            raise ValueError("KL and value coefficients must be nonnegative.")
        return cfg


def select_device(name: str):
    if name == "cpu" or (name == "auto" and not torch.cuda.is_available()):
        return torch.device("cpu")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with BF16 support is required for GPU runs.")
    return torch.device("cuda")


def seed_all(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
