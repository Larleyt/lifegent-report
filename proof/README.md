# Proof Bundle

This directory contains verbatim, unmodified audit artifacts exported from the private Lifegent research repository so any reader can independently verify every headline metric in the [main report](../README.md) on CPU with no model weights or GPU required.

> **Provenance note:** All 15 data files below are sealed originals copied verbatim without modification so their `SHA-256` checksums remain intact (this includes a short Russian metadata note inside `t98_energy_control/analysis.json`). In `t57_activation_probe/`, `SHA256SUMS` records the LF-normalized `predictions.csv` hash while `report.json:predictions_sha256` records the original CRLF hash written by Python's `csv.DictWriter` before Git LF normalization; `verify.py` verifies both. `.gitattributes` marks `proof/** -text` so all 15 files check out byte-identically across Windows, macOS, and Linux.

## Contents

| Directory | Experiment | What Is Included |
|---|---|---|
| `t139_ruleworld_confirm/` | **T-139** — Fresh RuleWorld confirmation (`Qwen3-8B`, 288 games) | `eval.jsonl` (all 288 evaluated games), `banks.json` (rendered learned & foreign rule banks + SHA-256), `dev_bank.json`, `report.json` |
| `t116_textworld_recall/` | **T-116** — Fresh TextWorld episodic recall (`Qwen3-8B`, 300 episodes) | `main-report.json`, `main-diagnostics.json` |
| `t130_t132_cooking/` | **T-130 & T-132** — Cooking domain checklist confound & futility stop | `t130_report.json`, `t132_report.json` |
| `t98_energy_control/` | **T-98** — Token-budget homeostasis vs. shuffled energy control | `analysis.json` |
| `t142_memory_trust/` | **T-142** — Memory trust under rule drift (CPU-only, 17 policies, 0 GPU hours) | `report.json`, `frozen.json`, `decisions.json` |
| `t57_activation_probe/` | **T-57** — Pre-action linear activation probe across 9 layers (`Qwen3-8B-4bit`, 220 worlds) | `predictions.csv` (all 236 attempts), `report.json`, `secondary.json` |

## How to Verify

Run from the repository root (requires Python 3.10+, **no third-party packages required**):

```bash
# 1. Verify all 15 file checksums, recompute T-139, T-57, and T-130/T-132
#    from raw/per-world records, and cross-check T-116, T-142, and T-98 reports
#    (safe under `python3 -O` — no bare `assert` statements):
python3 proof/verify.py

# 2. Prove verifier sensitivity with 5 in-memory RED/GREEN mutation tests
#    (corrupted hash, flipped outcome, within-arm paired permutation,
#     split leakage, inverted probe scores):
python3 proof/verify.py --self-test

# 3. Independently verify SHA-256 manifests using OS tools:
#    macOS:
(cd proof && shasum -a 256 -c SHA256SUMS)
#    Linux:
(cd proof && sha256sum -c SHA256SUMS)
```

If `numpy` is installed in the active Python environment, `proof/verify.py` uses `numpy.random.default_rng(57)` to reproduce the archived 10,000-sample T-57 cluster bootstrap 95% confidence intervals to `1e-9`. Without `numpy`, it uses Python's standard-library `random.Random(57)` and verifies identical point estimates (`1e-12`), negative lower bounds, and Monte Carlo agreement (`±0.015`).
