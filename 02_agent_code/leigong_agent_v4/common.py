"""Shared serialization. Dict insertion order is part of the historical fingerprints."""

import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "datasets/all_text_event_pairs.jsonl"
PLANS = Path(__file__).with_name("plans.jsonl")
MODELS = {
    "qwen": "qwen/qwen3.8-max",
    "sonnet": "anthropic/claude-sonnet-5-5",
    "sol": "openai/gpt-6.1-sol",
    "luna": "openai/gpt-6-luna",
    "flash": "deepseek/deepseek-flash-v4.1",
}


def enc(z):
    return json.dumps(z, ensure_ascii=False, separators=(",", ":"))


def sha(z):
    return hashlib.sha256((z if isinstance(z, str) else enc(z)).encode()).hexdigest()


def obj(s):
    t = s.strip()
    if t.startswith("~~~") or t.startswith(chr(96) * 3):
        t = "\n".join(t.splitlines()[1:-1]).strip()
    return json.loads(t)


def records(path):
    path = Path(path)
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)
