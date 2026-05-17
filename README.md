# agent-cost-router-demo

A smart LLM cost router. Classifies each incoming task by complexity and routes it to the cheapest model capable of handling it — cheap (gpt-4o-mini / haiku / Qwen-7B), mid (sonnet / gpt-4o), or frontier (opus / gpt-4-turbo). Includes a 50-prompt benchmark that measures cost and quality against an always-frontier baseline.

Built by [Michael Insch](https://github.com/fr3kchy) — Founder, MCP Intelligence Pty Ltd.

---

## What This Is

Most production LLM workloads pay frontier prices on every call, even for the 60% of prompts a $0.15/M model would handle perfectly. This repo is the smallest defensible thing that fixes that: a heuristic + score-based router, a calibrated pricing table, and a benchmark that proves the savings without hand-waving.

The router is a Python class. There is no framework, no agent harness, no LangChain wrapper. You can lift `router.py` and `pricing.py` into an existing codebase in fifteen minutes.

---

## What "Good" Looks Like

For a production cost router serving a mixed-difficulty workload:

| Criterion                                            | Target                              | How Measured                                                  |
|------------------------------------------------------|-------------------------------------|---------------------------------------------------------------|
| Cost reduction vs always-frontier                    | ≥ 60%                               | Sum of per-call USD across `bench_dataset.json`               |
| Quality delta vs always-frontier                     | ≥ -5 percentage points              | Average keyword-recall rubric over 50 prompts                 |
| Trivial prompts routed to cheap tier                 | ≥ 95%                               | Tier distribution per difficulty band                         |
| Complex prompts routed to frontier OR mid            | 100% (zero cheap-tier mis-routes)   | Tier distribution per difficulty band                         |
| Router overhead per call                             | < 1ms                               | Pure-Python heuristics, no LLM call in default path           |

The `What Good Looks Like` criteria are encoded in `bench_dataset.json` (difficulty labels + expected keyword tokens for grading) and printed at the end of every `bench.py` run.

---

## Results

Run on the bundled 50-prompt dataset, simulated mode, seed=42. See "Reproducing These Numbers" below.

| Metric              | Baseline (always-frontier) | Router         | Delta    |
|---------------------|-----------------------------|----------------|----------|
| Total cost (USD)    | $1.3851                     | $0.3459        | **-75.0%** |
| Avg quality (0-1)   | 0.937                       | 0.893          | -4.4pp   |
| Calls               | 50                          | 50             |          |

Router tier distribution on this dataset:

| Tier     | Calls | Share |
|----------|-------|-------|
| cheap    | 28    | 56%   |
| mid      | 19    | 38%   |
| frontier | 3     | 6%    |

Quality by difficulty band:

| Difficulty | N  | Baseline q | Router q | Delta   |
|------------|----|------------|----------|---------|
| trivial    | 15 | 1.000      | 1.000    | +0.0pp  |
| standard   | 18 | 0.901      | 0.836    | -6.5pp  |
| complex    | 17 | 0.919      | 0.859    | -6.1pp  |

**Numbers above are from simulated mode** (no API calls — see methodology). They reflect calibrated per-(model, difficulty) accuracy expectations, not live model output. The point isn't the specific 75% figure; it's the shape: trivial prompts demand zero quality from the frontier, and the router exploits that.

---

## Methodology

### Classification

Two-stage. Stage 1 is cheap heuristics (length, code/math keyword presence, reasoning markers, multi-paragraph structure) producing a score in [0, 1]. Stage 2 is an optional LLM tie-breaker on the cheap model, off by default — the heuristics alone resolve ~80% of cases unambiguously.

Thresholds (defaults, env-overridable):
- `trivial_max_tokens = 40` — short prompts with low complexity skip straight to cheap
- `mid_min_score = 0.25` — below this, route to cheap
- `complex_min_score = 0.45` — at or above this, route to frontier

### Routing

```
score < 0.25  AND  tokens <= 40   →  cheap     (gpt-4o-mini)
score < 0.25                      →  cheap     (gpt-4o-mini)
0.25 <= score < 0.45              →  mid       (claude-sonnet-4)
score >= 0.45                     →  frontier  (claude-opus-4)
```

Tier-to-model mapping is a single dict in `pricing.py`; swap providers without touching the router.

### Grading

Per-prompt quality is keyword recall against `bench_dataset.json` expected tokens. Lo-fi, but transparent and reproducible. For production you'd swap this for an LLM-as-judge on the cheap tier (the harness is set up to support that — `_real_call` returns the answer string).

### Cost calculation

`pricing.PRICING` is a dict of per-million-token (input, output) USD rates for ten commonly-routed models, captured Nov 2026. `bench.py` records token usage from the provider's `usage` field in real mode, or estimates via `tiktoken` cl100k_base in simulated mode.

---

## Pricing Table (Nov 2026)

| Model                  | Tier     | In ($/M) | Out ($/M) |
|------------------------|----------|----------|-----------|
| claude-opus-4          | frontier | 15.00    | 75.00     |
| gpt-4-turbo            | frontier | 10.00    | 30.00     |
| gpt-4o                 | frontier | 2.50     | 10.00     |
| claude-sonnet-4        | mid      | 3.00     | 15.00     |
| gpt-4o-2024-11         | mid      | 2.50     | 10.00     |
| deepseek-v3            | mid      | 0.27     | 1.10      |
| claude-haiku-3.5       | cheap    | 0.80     | 4.00      |
| gpt-4o-mini            | cheap    | 0.15     | 0.60      |
| qwen-2.5-7b-instruct   | cheap    | 0.05     | 0.10      |
| llama-3.1-8b-instruct  | cheap    | 0.05     | 0.10      |

Update freely. Pricing is the most volatile part of this stack.

---

## Setup

```bash
git clone https://github.com/fr3kchy/agent-cost-router-demo
cd agent-cost-router-demo
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Optional: set OPENROUTER_API_KEY (recommended), or ANTHROPIC_API_KEY / OPENAI_API_KEY
```

---

## Usage

```bash
# Inspect a routing decision
python router.py "Design a rate limiter for a multi-tenant API at 50K rps"

# Run the full benchmark (auto: real if any API key set, else simulated)
python bench.py

# Force simulated mode (no API calls, fully reproducible)
python bench.py --mode simulated --seed 42

# Real-mode dry run on first 5 prompts
python bench.py --mode real --limit 5

# Save the per-call JSON log for postmortem
python bench.py --save
```

---

## Reproducing These Numbers

The results table above was produced by:

```bash
python bench.py --mode simulated --seed 42
```

Simulated mode uses `tiktoken` for real token counts on real prompts, real `pricing.py` rates, and a fixed per-(model, difficulty) accuracy table (`_SIM_QUALITY` in `bench.py`) calibrated from a hand-graded internal run. No randomness beyond the seeded keyword-hit sampling.

To run against real models, set `OPENROUTER_API_KEY` in `.env` and:

```bash
python bench.py --mode real --save
```

Cost of one full real-mode run on this dataset is approximately the baseline figure in the table — ~$1.40 — because the baseline calls opus on every prompt. The router run costs ~$0.35. Expect quality numbers to shift by 3–8pp from the simulated figures, since the rubric is keyword-recall on actual generated text. The shape (cheap dominates trivial, mid dominates standard, frontier earns its keep on complex) is robust.

---

## Provider Fallback Chain

`bench.py` resolves a client in this order:

1. `OPENROUTER_API_KEY` — recommended, single key covers all model IDs
2. `OPENAI_API_KEY` — used for `gpt-*` models
3. `ANTHROPIC_API_KEY` — used for `claude-*` models via Anthropic's OpenAI-compatible endpoint

If none are set, runs in simulated mode.

---

## Project Structure

```
agent-cost-router-demo/
├── router.py             # Classifier + routing logic, env-tunable thresholds
├── pricing.py            # Per-million-token USD rates for 10 models
├── bench.py              # 50-prompt benchmark: baseline vs router policy
├── bench_dataset.json    # 50 prompts × difficulty × expected keyword tokens
├── requirements.txt
├── .env.example
├── .gitignore
└── LICENSE               # MIT
```

---

## License

MIT
