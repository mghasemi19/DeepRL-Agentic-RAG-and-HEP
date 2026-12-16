"""Dataset downloads, chat formatting, and an independent math evaluator."""

import csv
import gzip
import json
import random
import re
import shutil
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from urllib.request import urlopen

HH = "https://huggingface.co/datasets/Anthropic/hh-rlhf/resolve/d8d97fe/helpful-base"
GSM = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data"
TURN = re.compile(r"\n\n(Human|Assistant):")
NUMBER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
FINAL_ANSWER = re.compile(rf"^\s*Final answer:\s*\$?({NUMBER})\.?\s*$", re.I | re.M)


@dataclass(frozen=True)
class Preference:
    messages: list[dict[str, str]]
    chosen: str
    rejected: str


def download(url: str, path: Path) -> Path:
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    try:
        with urlopen(url, timeout=60) as response, partial.open("wb") as file:
            shutil.copyfileobj(response, file)
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)
    return path


def load_jsonl(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def parse_hh(row: dict) -> Preference | None:
    chosen_prefix, separator, chosen = row["chosen"].rpartition("\n\nAssistant:")
    rejected_prefix, other_separator, rejected = row["rejected"].rpartition(
        "\n\nAssistant:"
    )
    chosen, rejected = chosen.strip(), rejected.strip()
    if not separator or not other_separator or chosen_prefix != rejected_prefix:
        return None
    if not chosen or not rejected or chosen == rejected:
        return None

    start, *parts = TURN.split(chosen_prefix)
    if start.strip() or not parts:
        return None
    messages = []
    for index, (role, content) in enumerate(zip(parts[::2], parts[1::2])):
        expected = "Human" if index % 2 == 0 else "Assistant"
        if role != expected or not content.strip():
            return None
        messages.append(
            {
                "role": "user" if role == "Human" else "assistant",
                "content": content.strip(),
            }
        )
    if not messages or messages[-1]["role"] != "user":
        return None
    return Preference(messages, chosen, rejected)


def prompt_key(messages: list[dict[str, str]]) -> tuple:
    return tuple(
        (m["role"], " ".join(m["content"].casefold().split())) for m in messages
    )


def chat_ids(tokenizer, messages: list[dict[str, str]]) -> list[int]:
    # Render once, then tokenize without adding another set of special tokens.
    rendered = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    return tokenizer.encode(rendered, add_special_tokens=False)


def preference_ids(tokenizer, pair: Preference) -> tuple[list[int], list[int]]:
    prefix = chat_ids(tokenizer, pair.messages)
    chosen = tokenizer.encode(pair.chosen, add_special_tokens=False)
    rejected = tokenizer.encode(pair.rejected, add_special_tokens=False)
    return prefix + chosen + [tokenizer.eos_token_id], prefix + rejected + [
        tokenizer.eos_token_id
    ]


def hh_pairs(
    cache: Path,
    split: str,
    limit: int,
    max_tokens: int,
    tokenizer,
    seed: int,
    excluded: set,
) -> list[Preference]:
    path = download(f"{HH}/{split}.jsonl.gz", cache / f"hh-{split}.jsonl.gz")
    rows = load_jsonl(path)
    random.Random(seed).shuffle(rows)
    seen = set(excluded)
    pairs = []
    for row in rows:
        pair = parse_hh(row)
        if pair is None:
            continue
        key = prompt_key(pair.messages)
        if key in seen or max(map(len, preference_ids(tokenizer, pair))) > max_tokens:
            continue
        seen.add(key)
        pairs.append(pair)
        if len(pairs) == limit:
            return pairs
    raise ValueError(
        f"Only {len(pairs)} usable HH {split} pairs for a requested {limit}."
    )


def gsm_examples(cache: Path, split: str, seed: int) -> list[dict]:
    path = download(f"{GSM}/{split}.jsonl", cache / f"gsm-{split}.jsonl")
    rows = load_jsonl(path)
    for index, row in enumerate(rows):
        row["id"] = f"{split}-{index:04d}"
    random.Random(seed).shuffle(rows)
    return rows


def math_messages(question: str) -> list[dict[str, str]]:
    return [
        {
            "role": "user",
            "content": question
            + (
                "\nShow the calculation in one or two sentences. "
                "On the last line write Final answer: followed by only the number."
            ),
        }
    ]


def math_prompts(rows, tokenizer, limit: int, max_prompt: int):
    examples = []
    for row in rows:
        ids = chat_ids(tokenizer, math_messages(row["question"]))
        if len(ids) <= max_prompt:
            examples.append((row, ids))
        if len(examples) == limit:
            return examples
    raise ValueError(
        f"Only {len(examples)} math prompts fit the configured context limit."
    )


def numeric_result(text: str) -> Decimal | None:
    matches = FINAL_ANSWER.findall(text)
    return Decimal(matches[-1].replace(",", "")) if matches else None


def reference_result(solution: str) -> Decimal:
    return Decimal(solution.rsplit("####", 1)[1].strip().replace(",", ""))


def read_preferences(path: Path, allowed: dict[str, dict]) -> list[Preference]:
    pairs, seen = [], set()
    with path.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            choice = row["preference"].strip().upper()
            if choice in {"", "TIE"}:
                continue
            row_id = row["id"]
            if choice not in {"A", "B"} or row_id not in allowed or row_id in seen:
                raise ValueError(
                    f"Expected a unique GSM8K train ID and preference A or B: {row_id}"
                )
            a, b = row["A"].strip(), row["B"].strip()
            if not a or not b or a == b:
                raise ValueError(f"Expected two distinct responses for {row_id}")
            seen.add(row_id)
            chosen, rejected = (a, b) if choice == "A" else (b, a)
            pairs.append(
                Preference(math_messages(allowed[row_id]["question"]), chosen, rejected)
            )
    if not pairs:
        raise ValueError("The review CSV has no completed A/B preferences.")
    return pairs
