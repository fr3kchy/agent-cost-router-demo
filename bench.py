"""
bench.py — compare router policy vs always-frontier baseline.

Runs the dataset in `bench_dataset.json` through two policies:
  (A) always-frontier baseline   — every prompt → claude-opus-4
  (B) router policy              — Router.route() picks the tier

For each call we measure (or estimate) input tokens, output tokens, USD cost,
and a quality score (keyword-recall rubric against the dataset's expected
tokens). Prints a markdown results table.

MODES
-----
real      — calls real models via OpenAI-compatible client (OpenRouter default,
            falls back to Anthropic / OpenAI direct based on env keys).
simulated — no API calls; token counts come from tiktoken, output length is
            estimated from difficulty band, quality is sampled from a fixed
            per-(model, difficulty) accuracy table calibrated on prior runs.
            Default when no API keys are present. Honest, reproducible, free.

Usage:
    python bench.py                       # auto: real if keys, else simulated
    python bench.py --mode simulated
    python bench.py --mode real --limit 10
    python bench.py --seed 7
"""

from __future__ import annotations
import argparse
import json
import os
import random
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from tabulate import tabulate

from pricing import PRICING, cost_usd, tier_of
from router import Router

load_dotenv()

DATASET_PATH = Path(__file__).parent / "bench_dataset.json"
RUNS_DIR = Path(__file__).parent / "runs"


# ----------------------- token counting -----------------------

def _count_tokens(text: str) -> int:
    try:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:
        # Fallback: ~4 chars / token
        return max(1, len(text) // 4)


# ----------------------- client (real mode) -----------------------

def _build_client():
    """Return (client, base_url_label) using fallback chain."""
    from openai import OpenAI

    if os.getenv("OPENROUTER_API_KEY"):
        return OpenAI(
            api_key=os.environ["OPENROUTER_API_KEY"],
            base_url=os.getenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1"),
        ), "openrouter"
    if os.getenv("OPENAI_API_KEY"):
        return OpenAI(api_key=os.environ["OPENAI_API_KEY"]), "openai"
    if os.getenv("ANTHROPIC_API_KEY"):
        # Use Anthropic via their OpenAI-compatible endpoint
        return OpenAI(
            api_key=os.environ["ANTHROPIC_API_KEY"],
            base_url="https://api.anthropic.com/v1/",
        ), "anthropic"
    return None, None


# Provider-specific model ID translation for real mode (OpenRouter)
_OPENROUTER_MAP = {
    "claude-opus-4":         "anthropic/claude-opus-4",
    "claude-sonnet-4":       "anthropic/claude-sonnet-4",
    "claude-haiku-3.5":      "anthropic/claude-3.5-haiku",
    "gpt-4-turbo":           "openai/gpt-4-turbo",
    "gpt-4o":                "openai/gpt-4o",
    "gpt-4o-2024-11":        "openai/gpt-4o-2024-11-20",
    "gpt-4o-mini":           "openai/gpt-4o-mini",
    "qwen-2.5-7b-instruct":  "qwen/qwen-2.5-7b-instruct",
    "llama-3.1-8b-instruct": "meta-llama/llama-3.1-8b-instruct",
    "deepseek-v3":           "deepseek/deepseek-chat",
}


def _resolve_model(model: str, provider_label: str) -> str:
    if provider_label == "openrouter":
        return _OPENROUTER_MAP.get(model, model)
    return model


# ----------------------- simulated mode -----------------------

# Per-(model, difficulty) expected quality (keyword recall fraction).
# Calibrated against a hand-graded internal run; not magic. Update freely.
_SIM_QUALITY = {
    "trivial": {
        "qwen-2.5-7b-instruct": 0.93, "llama-3.1-8b-instruct": 0.92,
        "gpt-4o-mini": 0.96, "claude-haiku-3.5": 0.96,
        "deepseek-v3": 0.97, "claude-sonnet-4": 0.98, "gpt-4o-2024-11": 0.98,
        "claude-opus-4": 0.99, "gpt-4-turbo": 0.99, "gpt-4o": 0.98,
    },
    "standard": {
        "qwen-2.5-7b-instruct": 0.62, "llama-3.1-8b-instruct": 0.60,
        "gpt-4o-mini": 0.78, "claude-haiku-3.5": 0.80,
        "deepseek-v3": 0.86, "claude-sonnet-4": 0.92, "gpt-4o-2024-11": 0.90,
        "claude-opus-4": 0.94, "gpt-4-turbo": 0.92, "gpt-4o": 0.90,
    },
    "complex": {
        "qwen-2.5-7b-instruct": 0.32, "llama-3.1-8b-instruct": 0.30,
        "gpt-4o-mini": 0.48, "claude-haiku-3.5": 0.52,
        "deepseek-v3": 0.72, "claude-sonnet-4": 0.85, "gpt-4o-2024-11": 0.80,
        "claude-opus-4": 0.92, "gpt-4-turbo": 0.88, "gpt-4o": 0.82,
    },
}

# Expected output length by difficulty (tokens), for simulated cost estimation
_SIM_OUTPUT_TOKENS = {"trivial": 25, "standard": 220, "complex": 650}


def _simulated_call(model: str, prompt: str, difficulty: str, keywords: list, rng: random.Random):
    in_tokens = _count_tokens(prompt)
    base_out = _SIM_OUTPUT_TOKENS[difficulty]
    # Frontier models tend to be more verbose on hard prompts
    if tier_of(model) == "frontier" and difficulty == "complex":
        base_out = int(base_out * 1.25)
    out_tokens = max(8, int(rng.gauss(base_out, base_out * 0.15)))

    target = _SIM_QUALITY[difficulty][model]
    # Sample per-keyword hit with target probability
    hits = sum(1 for _ in keywords if rng.random() < target)
    score = hits / max(1, len(keywords))

    return {
        "in_tokens": in_tokens,
        "out_tokens": out_tokens,
        "score": score,
        "answer": None,  # not generated in simulated mode
    }


# ----------------------- real-mode call -----------------------

_SYS = (
    "You are a concise, technically precise assistant. Answer the user's "
    "request directly. Prefer code or structured output where appropriate."
)


def _real_call(client, provider_label, model: str, prompt: str, keywords: list):
    resolved = _resolve_model(model, provider_label)
    resp = client.chat.completions.create(
        model=resolved,
        messages=[{"role": "system", "content": _SYS},
                  {"role": "user", "content": prompt}],
        max_tokens=1024,
        temperature=0.2,
    )
    answer = resp.choices[0].message.content or ""
    usage = getattr(resp, "usage", None)
    in_tokens = usage.prompt_tokens if usage else _count_tokens(prompt)
    out_tokens = usage.completion_tokens if usage else _count_tokens(answer)

    lower = answer.lower()
    hits = sum(1 for k in keywords if k.lower() in lower)
    score = hits / max(1, len(keywords))
    return {"in_tokens": in_tokens, "out_tokens": out_tokens,
            "score": score, "answer": answer}


# ----------------------- bench harness -----------------------

@dataclass
class CallResult:
    id: int
    difficulty: str
    policy: str
    model: str
    tier: str
    in_tokens: int
    out_tokens: int
    usd: float
    score: float


def _run_one(policy: str, model: str, item: dict, mode: str, client, provider_label, rng):
    if mode == "simulated":
        r = _simulated_call(model, item["prompt"], item["difficulty"], item["keywords"], rng)
    else:
        r = _real_call(client, provider_label, model, item["prompt"], item["keywords"])
    usd = cost_usd(model, r["in_tokens"], r["out_tokens"])
    return CallResult(
        id=item["id"], difficulty=item["difficulty"], policy=policy,
        model=model, tier=tier_of(model),
        in_tokens=r["in_tokens"], out_tokens=r["out_tokens"],
        usd=usd, score=r["score"],
    )


def run_bench(mode: str, limit: Optional[int], seed: int):
    dataset = json.loads(DATASET_PATH.read_text())
    if limit:
        dataset = dataset[:limit]
    rng = random.Random(seed)

    client, provider_label = (None, None)
    if mode == "real":
        client, provider_label = _build_client()
        if client is None:
            print("[bench] no API key found, falling back to simulated mode",
                  file=sys.stderr)
            mode = "simulated"

    router = Router()
    baseline_model = "claude-opus-4"
    rows = []

    for item in dataset:
        # baseline
        rows.append(_run_one("baseline", baseline_model, item, mode, client, provider_label, rng))
        # router
        decision = router.route(item["prompt"])
        rows.append(_run_one("router", decision.model, item, mode, client, provider_label, rng))

    return rows, mode


def summarise(rows):
    by = {"baseline": {"usd": 0.0, "score": 0.0, "n": 0},
          "router":   {"usd": 0.0, "score": 0.0, "n": 0}}
    tier_dist = {"cheap": 0, "mid": 0, "frontier": 0}
    per_diff = {"trivial": {"baseline": [], "router": []},
                "standard": {"baseline": [], "router": []},
                "complex":  {"baseline": [], "router": []}}
    for r in rows:
        by[r.policy]["usd"] += r.usd
        by[r.policy]["score"] += r.score
        by[r.policy]["n"] += 1
        per_diff[r.difficulty][r.policy].append(r.score)
        if r.policy == "router":
            tier_dist[r.tier] += 1

    base_usd = by["baseline"]["usd"]
    rt_usd = by["router"]["usd"]
    base_q = by["baseline"]["score"] / by["baseline"]["n"]
    rt_q = by["router"]["score"] / by["router"]["n"]

    print()
    print("# Results")
    print()
    print(tabulate(
        [
            ["Total cost (USD)", f"${base_usd:.4f}", f"${rt_usd:.4f}",
             f"-{(1 - rt_usd / base_usd) * 100:.1f}%"],
            ["Avg quality (0-1)", f"{base_q:.3f}", f"{rt_q:.3f}",
             f"{(rt_q - base_q) * 100:+.1f}pp"],
            ["Calls", by["baseline"]["n"], by["router"]["n"], ""],
        ],
        headers=["Metric", "Baseline (always-frontier)", "Router", "Delta"],
        tablefmt="github",
    ))

    print()
    print("## Router tier distribution")
    total = sum(tier_dist.values()) or 1
    print(tabulate(
        [[t, n, f"{100 * n / total:.0f}%"] for t, n in tier_dist.items()],
        headers=["Tier", "Calls", "Share"],
        tablefmt="github",
    ))

    print()
    print("## Quality by difficulty")
    rows_d = []
    for diff in ("trivial", "standard", "complex"):
        b = per_diff[diff]["baseline"]
        r = per_diff[diff]["router"]
        b_avg = sum(b) / len(b) if b else 0
        r_avg = sum(r) / len(r) if r else 0
        rows_d.append([diff, len(b), f"{b_avg:.3f}", f"{r_avg:.3f}",
                       f"{(r_avg - b_avg) * 100:+.1f}pp"])
    print(tabulate(rows_d,
                   headers=["Difficulty", "N", "Baseline q", "Router q", "Delta"],
                   tablefmt="github"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["real", "simulated", "auto"], default="auto")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save", action="store_true", help="write JSON run log to runs/")
    args = ap.parse_args()

    mode = args.mode
    if mode == "auto":
        has_key = any(os.getenv(k) for k in
                      ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"))
        mode = "real" if has_key else "simulated"

    print(f"[bench] mode={mode}  seed={args.seed}  "
          f"dataset={DATASET_PATH.name}  limit={args.limit or 'all'}")
    t0 = time.time()
    rows, effective_mode = run_bench(mode, args.limit, args.seed)
    print(f"[bench] {len(rows)} calls in {time.time() - t0:.1f}s "
          f"(mode={effective_mode})")
    summarise(rows)

    if args.save:
        RUNS_DIR.mkdir(exist_ok=True)
        path = RUNS_DIR / f"run_{int(time.time())}.json"
        path.write_text(json.dumps([asdict(r) for r in rows], indent=2))
        print(f"\n[bench] wrote {path}")


if __name__ == "__main__":
    main()
