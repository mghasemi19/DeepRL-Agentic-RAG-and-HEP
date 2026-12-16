"""Machine-readable metrics and before/after math evaluation."""

import json


def log_metrics(path, metrics):
    line = json.dumps(metrics, ensure_ascii=False, allow_nan=False)
    with path.open("a", encoding="utf-8") as file:
        file.write(line + "\n")
    print(line, flush=True)


def evaluate(cfg, cache, run, tokenizer, device):
    from .data import gsm_examples, math_prompts, numeric_result, reference_result
    from .model import (
        ActorCritic,
        generate,
        ids_tensor,
        load_checkpoint,
        reference_policy,
    )

    policy = ActorCritic(device).eval()
    load_checkpoint(policy, run / "policy.safetensors")
    rows = gsm_examples(cache, "test", cfg.seed)
    examples = math_prompts(rows, tokenizer, cfg.eval_examples, cfg.max_prompt_tokens)
    results = []
    with (run / "evaluation.jsonl").open("x", encoding="utf-8") as file:
        for row, ids in examples:
            prompt = ids_tensor(ids, device)
            with reference_policy(policy.actor):
                baseline = generate(
                    policy.actor, prompt, cfg.eval_response_tokens, sample=False
                )
            tuned = generate(
                policy.actor, prompt, cfg.eval_response_tokens, sample=False
            )
            expected = reference_result(row["answer"])
            result = {
                "id": row["id"],
                "question": row["question"],
                "expected": str(expected),
            }
            for name, tokens in (("baseline", baseline), ("ppo", tuned)):
                response = tokenizer.decode(
                    tokens[len(ids) :], skip_special_tokens=True
                )
                answer = numeric_result(response)
                result[name] = {
                    "response": response,
                    "answer": str(answer) if answer is not None else None,
                    "correct": answer == expected,
                    "tokens": len(tokens) - len(ids),
                }
            results.append(result)
            file.write(json.dumps(result, ensure_ascii=False) + "\n")

    summary = {"examples": len(results)}
    for name in ("baseline", "ppo"):
        n = len(results)
        summary[name] = {
            "exact_match": sum(row[name]["correct"] for row in results) / n,
            "parse_rate": sum(row[name]["answer"] is not None for row in results) / n,
            "mean_response_tokens": sum(row[name]["tokens"] for row in results) / n,
        }
    (run / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
