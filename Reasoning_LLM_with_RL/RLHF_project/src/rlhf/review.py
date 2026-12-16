"""Collect optional human preferences on GSM8K training questions."""

import csv

from .data import gsm_examples, math_prompts
from .model import generate, ids_tensor, load_backbone


def export_review(cfg, cache, path, tokenizer, device, count):
    if path.exists():
        raise FileExistsError(f"Your review file already exists: {path}")
    model = load_backbone(device)
    rows = gsm_examples(cache, "train", cfg.seed + 1)
    examples = math_prompts(rows, tokenizer, count, cfg.max_prompt_tokens)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(
            file, fieldnames=["id", "question", "A", "B", "preference", "notes"]
        )
        writer.writeheader()
        for row, ids in examples:
            prompt = ids_tensor(ids, device)
            responses = []
            for _ in range(2):
                tokens = generate(model, prompt, cfg.response_tokens, sample=True)
                responses.append(
                    tokenizer.decode(tokens[len(ids) :], skip_special_tokens=True)
                )
            writer.writerow(
                {
                    "id": row["id"],
                    "question": row["question"],
                    "A": responses[0],
                    "B": responses[1],
                }
            )
    print(f"Review sheet saved to {path}")
