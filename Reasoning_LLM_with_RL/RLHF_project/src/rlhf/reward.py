"""Fit a scalar reward model to chosen and rejected answers."""

import random

import torch
from torch.nn import functional as F

from .data import gsm_examples, hh_pairs, preference_ids, prompt_key, read_preferences
from .model import RewardModel, ids_tensor, save_checkpoint, trainable


def pairwise_loss(chosen, rejected):
    # P(chosen preferred) = sigmoid(chosen - rejected). Minimize negative log P.
    return F.softplus(rejected - chosen)


def prepare_pairs(cfg, cache, tokenizer, labels):
    validation = hh_pairs(
        cache,
        "test",
        cfg.validation_pairs,
        cfg.max_pair_tokens,
        tokenizer,
        cfg.seed,
        set(),
    )
    train = hh_pairs(
        cache,
        "train",
        cfg.reward_pairs,
        cfg.max_pair_tokens,
        tokenizer,
        cfg.seed,
        {prompt_key(pair.messages) for pair in validation},
    )
    if labels is not None:
        allowed = {row["id"]: row for row in gsm_examples(cache, "train", cfg.seed)}
        local = read_preferences(labels, allowed)
        if any(
            max(map(len, preference_ids(tokenizer, pair))) > cfg.max_pair_tokens
            for pair in local
        ):
            raise ValueError(
                "A labeled pair exceeds max_pair_tokens. Increase the limit or shorten the response."
            )
        train.extend(local)
    return train, validation


def pair_scores(model, pair, device):
    chosen_ids, rejected_ids = pair
    return model(ids_tensor(chosen_ids, device)), model(
        ids_tensor(rejected_ids, device)
    )


@torch.no_grad()
def validate(model, pairs, device):
    losses, accuracy = [], []
    for pair in pairs:
        chosen, rejected = pair_scores(model, pair, device)
        losses.append(pairwise_loss(chosen, rejected).item())
        accuracy.append(
            1.0 if chosen > rejected else 0.5 if chosen == rejected else 0.0
        )
    return sum(losses) / len(losses), sum(accuracy) / len(accuracy)


def train_reward(cfg, cache, run, tokenizer, device, labels=None):
    from .report import log_metrics

    train, validation = prepare_pairs(cfg, cache, tokenizer, labels)
    train = [preference_ids(tokenizer, pair) for pair in train]
    validation = [preference_ids(tokenizer, pair) for pair in validation]
    model = RewardModel(device)
    parameters = list(trainable(model).values())
    optimizer = torch.optim.AdamW(parameters, lr=cfg.reward_lr)
    rng = random.Random(cfg.seed)
    best_loss = float("inf")
    for epoch in range(1, cfg.reward_epochs + 1):
        rng.shuffle(train)
        total_loss = 0.0
        for pair in train:
            optimizer.zero_grad(set_to_none=True)
            chosen, rejected = pair_scores(model, pair, device)
            # The pairwise objective is invariant to shifting both scores.
            # A small centering term reduces arbitrary offsets in terminal rewards.
            ranking_loss = pairwise_loss(chosen, rejected)
            loss = ranking_loss + 0.01 * ((chosen + rejected) / 2).square()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            optimizer.step()
            total_loss += ranking_loss.item()

        validation_loss, validation_accuracy = validate(model, validation, device)
        if validation_loss < best_loss:
            save_checkpoint(model, run / "reward.safetensors")
            best_loss = validation_loss
        log_metrics(
            run / "reward_metrics.jsonl",
            {
                "epoch": epoch,
                "train_pairs": len(train),
                "validation_pairs": len(validation),
                "train_loss": total_loss / len(train),
                "validation_loss": validation_loss,
                "validation_accuracy": validation_accuracy,
            },
        )
