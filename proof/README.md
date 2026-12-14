# Proof Bundle

This folder contains unmodified audit logs and reports exported directly from Lifegent's experiments so anyone can verify the headline numbers in the [main article](../README.md) offline on a regular CPU—no GPU or model weights needed.

> **Provenance note:** All 15 data files below are sealed originals copied byte-for-byte without editing so their `SHA-256` checksums remain intact (this includes a short Russian metadata note inside `energy_control/analysis.json`). In `activation_probe/`, `SHA256SUMS` records the LF-normalized `predictions.csv` hash while `report.json:predictions_sha256` records the original CRLF hash written by Python's `csv.DictWriter` before Git LF normalization; `verify.py` checks both. `.gitattributes` marks `proof/** -text` so all 15 files check out byte-identically across Windows, macOS, and Linux.

## What Is Inside

| Folder | Experiment | Included Files |
|---|---|---|
| `ruleworld_confirm/` | **Autonomous rule learning in RuleWorld** (`Qwen3-8B`, 288 games) | `eval.jsonl` (all 288 evaluated games), `banks.json` (rendered learned & foreign rule banks + SHA-256), `dev_bank.json`, `report.json` |
| `textworld_recall/` | **Episodic memory cards in TextWorld** (`Qwen3-8B`, 300 episodes) | `main-report.json`, `main-diagnostics.json` |
| `cooking_checklist/` | **Cooking checklist confound & separation** (28 fresh worlds) | `error_cards_report.json`, `checklist_separation_report.json` |
| `energy_control/` | **Token-budget energy meter vs. shuffled placebo** | `analysis.json` |
| `memory_drift/` | **Rule-drift memory trust** (CPU-only, 17 policies, 0 GPU hours) | `report.json`, `frozen.json`, `decisions.json` |
| `activation_probe/` | **Hidden-layer outcome probe** (9 layers of `Qwen3-8B-4bit`, 220 worlds) | `predictions.csv` (all 236 attempts), `report.json`, `secondary.json` |

## How to Verify

Run from the repository root (requires Python 3.10+, **no third-party packages required**):

```bash
# 1. Verify all 15 file checksums, recompute RuleWorld, activation-probe,
#    and Cooking results from raw/per-world logs, and cross-check TextWorld,
#    rule-drift, and energy-control reports (safe under `python3 -O`):
python3 proof/verify.py

# 2. Prove verifier sensitivity with 5 in-memory RED/GREEN mutation tests
#    (corrupted hash, flipped outcome, within-arm paired permutation,
#     train/test world leakage, inverted probe scores):
python3 proof/verify.py --self-test

# 3. Independently verify SHA-256 manifests using OS tools:
#    macOS:
(cd proof && shasum -a 256 -c SHA256SUMS)
#    Linux:
(cd proof && sha256sum -c SHA256SUMS)
```

If `numpy` is installed, `proof/verify.py` uses `numpy.random.default_rng(57)` to reproduce the archived 10,000-sample cluster bootstrap 95% confidence intervals for the hidden-layer probe to `1e-9`. Without `numpy`, it uses Python's standard-library `random.Random(57)` and verifies identical point estimates (`1e-12`), negative lower bounds, and Monte Carlo agreement (`±0.015`).
