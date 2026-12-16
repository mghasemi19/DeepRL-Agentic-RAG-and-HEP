"""Command line entry points for the RLHF pipeline."""

import argparse
import gc
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import torch

from .config import Config, seed_all, select_device
from .model import MODEL_ID, REVISION, load_tokenizer
from .ppo import train_policy
from .report import evaluate
from .review import export_review
from .reward import train_reward


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "reward", "ppo", "evaluate", "review"))
    parser.add_argument("--config", type=Path, default=Path("configs/smoke.json"))
    parser.add_argument("--run-dir", type=Path, default=Path("runs/smoke"))
    parser.add_argument("--cache", type=Path, default=Path("data/cache"))
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--labels", type=Path, help="Reviewed CSV for reward training")
    parser.add_argument(
        "--review-file", type=Path, default=Path("data/math_review.csv")
    )
    parser.add_argument("--review-count", type=int, default=16)
    return parser.parse_args()


def create_run(run, cfg, labels):
    run.mkdir(parents=True, exist_ok=False)
    manifest = {
        "config": asdict(cfg),
        "model": MODEL_ID,
        "model_revision": REVISION,
        "human_labels_sha256": hashlib.sha256(labels.read_bytes()).hexdigest()
        if labels
        else None,
    }
    (run / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def check_run(run, cfg):
    actual = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    if actual["config"] != asdict(cfg) or actual["model_revision"] != REVISION:
        raise ValueError(
            "Use the original config and model revision for this run directory."
        )


def main():
    args = arguments()
    cfg = Config.from_file(args.config)
    device = select_device(args.device)
    seed_all(cfg.seed)
    print(
        f"Device: {torch.cuda.get_device_name(device) if device.type == 'cuda' else device}",
        flush=True,
    )
    tokenizer = load_tokenizer()
    if args.stage == "review":
        if args.review_count <= 0:
            raise ValueError("--review-count must be positive.")
        export_review(
            cfg, args.cache, args.review_file, tokenizer, device, args.review_count
        )
        return

    run = args.run_dir
    if args.stage in {"reward", "run"}:
        create_run(run, cfg, args.labels)
        train_reward(cfg, args.cache, run, tokenizer, device, args.labels)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    else:
        check_run(run, cfg)

    if args.stage in {"ppo", "run"}:
        if (run / "ppo_metrics.jsonl").exists():
            raise FileExistsError(
                f"PPO already started in {run}. Use a fresh run directory."
            )
        seed_all(cfg.seed)
        train_policy(cfg, args.cache, run, tokenizer, device)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if args.stage in {"evaluate", "run"}:
        evaluate(cfg, args.cache, run, tokenizer, device)


if __name__ == "__main__":
    main()
