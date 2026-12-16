"""A single GPU PPO loop with token actions and terminal preference rewards."""

from dataclasses import dataclass

import torch

from .data import gsm_examples, math_prompts
from .model import (
    ActorCritic,
    RewardModel,
    generate,
    ids_tensor,
    load_checkpoint,
    reference_policy,
    save_checkpoint,
    trainable,
)
from .report import log_metrics


@dataclass
class Rollout:
    tokens: torch.Tensor
    prompt_length: int
    old_logp: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor
    reward_score: float
    sampled_reference_kl: float
    shaped_return: float


def gae(rewards, values, gamma, lam):
    """Compute per-token advantages and targets, treating generation end as terminal."""
    advantages = torch.zeros_like(rewards)
    next_value = carry = rewards.new_zeros(())
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * next_value - values[t]
        carry = delta + gamma * lam * carry
        advantages[t] = carry
        next_value = values[t]
    return advantages, advantages + values


def ppo_loss(logp, old_logp, advantages, values, returns, clip, value_coef):
    ratio = (logp - old_logp).exp()
    clipped = ratio.clamp(1 - clip, 1 + clip)
    policy_loss = -torch.minimum(ratio * advantages, clipped * advantages).mean()
    value_loss = 0.5 * (values - returns).square().mean()
    loss = policy_loss + value_coef * value_loss
    clip_fraction = ((ratio - 1).abs() > clip).float().mean()
    return loss, policy_loss, value_loss, clip_fraction


@torch.no_grad()
def collect(policy, reward_model, tokenizer, prompt, cfg):
    tokens = generate(policy.actor, prompt, cfg.response_tokens, sample=True)
    old_logp, old_values = policy.action_scores(tokens, len(prompt))
    # The reference stays fixed even as the rollout policy changes between updates.
    with reference_policy(policy.actor):
        ref_logp, _ = policy.action_scores(tokens, len(prompt), include_values=False)

    # Match the reward model's training format, with an EOS marker at the end.
    reward_tokens = tokens
    if tokens[-1].item() != tokenizer.eos_token_id:
        reward_tokens = torch.cat((tokens, tokens.new_tensor([tokenizer.eos_token_id])))
    terminal_score = reward_model(reward_tokens).clamp(-5, 5)

    # A sampled log ratio can be negative. Its expectation under the rollout policy is KL.
    sampled_kl = old_logp - ref_logp
    rewards = -cfg.kl_coef * sampled_kl
    rewards[-1] += terminal_score
    advantages, returns = gae(rewards, old_values, cfg.gamma, cfg.gae_lambda)
    return Rollout(
        tokens,
        len(prompt),
        old_logp,
        advantages,
        returns,
        terminal_score.item(),
        sampled_kl.mean().item(),
        rewards.sum().item(),
    )


def update_policy(policy, optimizer, batch, cfg):
    # Each epoch reuses the same rollout probabilities and value targets.
    parameters = list(trainable(policy).values())
    total_tokens = sum(len(row.old_logp) for row in batch)
    totals = [0.0, 0.0, 0.0]
    for _ in range(cfg.ppo_epochs):
        optimizer.zero_grad(set_to_none=True)
        for row in batch:
            logp, values = policy.action_scores(row.tokens, row.prompt_length)
            loss, policy_loss, value_loss, clip_fraction = ppo_loss(
                logp,
                row.old_logp,
                row.advantages,
                values,
                row.returns,
                cfg.clip,
                cfg.value_coef,
            )
            # Weight by token count and release this response's graph before scoring the next.
            weight = len(row.old_logp) / total_tokens
            (loss * weight).backward()
            for index, metric in enumerate((policy_loss, value_loss, clip_fraction)):
                totals[index] += metric.detach().item() * weight / cfg.ppo_epochs
        torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        optimizer.step()
    return dict(zip(("policy_loss", "value_loss", "clip_fraction"), totals))


def train_policy(cfg, cache, run, tokenizer, device):
    rows = gsm_examples(cache, "train", cfg.seed)
    prompts = math_prompts(
        rows, tokenizer, cfg.ppo_updates * cfg.rollouts, cfg.max_prompt_tokens
    )
    reward_model = RewardModel(device)
    load_checkpoint(reward_model, run / "reward.safetensors")
    reward_model.eval().requires_grad_(False)
    policy = ActorCritic(device).eval()
    optimizer = torch.optim.AdamW(
        [
            {"params": list(trainable(policy.actor).values()), "lr": cfg.actor_lr},
            {"params": list(policy.value.parameters()), "lr": cfg.critic_lr},
        ]
    )
    for update in range(cfg.ppo_updates):
        offset = update * cfg.rollouts
        batch = [
            collect(policy, reward_model, tokenizer, ids_tensor(ids, device), cfg)
            for _, ids in prompts[offset : offset + cfg.rollouts]
        ]
        metrics = update_policy(policy, optimizer, batch, cfg)
        log_metrics(
            run / "ppo_metrics.jsonl",
            {
                "update": update + 1,
                "rollouts": len(batch),
                "reward_mean": sum(row.reward_score for row in batch) / len(batch),
                "ref_log_ratio_mean": sum(row.sampled_reference_kl for row in batch)
                / len(batch),
                "shaped_return_mean": sum(row.shaped_return for row in batch)
                / len(batch),
                "response_tokens_mean": sum(len(row.old_logp) for row in batch)
                / len(batch),
                **metrics,
            },
        )
        if (update + 1) % 5 == 0 or update + 1 == cfg.ppo_updates:
            save_checkpoint(policy, run / "policy.safetensors")
