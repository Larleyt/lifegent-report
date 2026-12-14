# Lifegent — Empirical Research Report

**Functional Affect, Self-Distilled Memory, and Sham-Controlled Evaluations on Local LLMs**

`Independent Research Project` · `Aug–Dec 2026` · `Local Qwen3-8B (Apple Silicon MLX & RTX GPU)` · `1,010 commits` · `129 closed tasks` · `175 audit records` · `2,912 automated tests`

---

## TL;DR

**Lifegent** is an independent research and engineering project testing a concrete hypothesis: *can a compact internal state—**functional affect** (valence V ∈ [−1, 1], arousal A ∈ [0, 1], and token-budget homeostasis)—plus episodic/rule memory measurably improve a local LLM agent's decisions, reasoning efficiency, and memory selection, when judged against **matched sham controls**?*

Every mechanism is evaluated in deterministic environments (TextWorld and a custom procedural benchmark, **RuleWorld**) where an engine—not an LLM judge or a human—scores outcomes. A mechanism only counts as working if it beats both the baseline agent and a matched control (random/shuffled readings, foreign memory, or a simpler direct detector) on fresh holdout tasks under pre-registered statistical gates.

> **Anti-hype boundary:** "Functional affect," "valence," and "interoception" are strictly names for numeric state variables in code—not emotions, sentience, or consciousness. Safety stop-lines (bounded short-lived negative states, zero coupling between negative state and shutdown) were pre-registered before the first run.

### Summary of Experimental Results

Both confirmed wins and falsified hypotheses are reported below. Every artifact linked to `proof/` is `SHA-256`-verified offline on CPU with zero external dependencies, with raw-record recomputation for `T-139`, `T-57`, and `T-130/T-132`.

| Experiment | Setup | Observed Result | Verdict | Proof Artifact |
|---|---|---|---|---|
| **T-139** — Autonomous nightly rule distillation (`RuleWorld`) | Fresh procedural ruleset, 96 unseen parts × 3 arms (288 games, `Qwen3-8B`) | Learned rules **87/96 (90.6%)** vs. no rules **59/96 (61.5%, `p_holm = 9.71e-7`)** vs. adapted foreign rules **28/96 (29.2%, `p_holm = 3.47e-18`)**; `near_miss` **24/24** | **Confirmed** | [`proof/t139_ruleworld_confirm/`](proof/t139_ruleworld_confirm/report.json) |
| **T-116** — Episodic card recall (`TextWorld`) | 50 fresh worlds × 2 repeats × 3 arms (300 episodes, `Qwen3-8B`) | Standard recall **72/100** vs. no memory **47/100** (`+25 pp`, 95% LCB `+16 pp`, `p = 0.00035`) vs. foreign card **52/100** (`+20 pp`, 95% LCB `+12 pp`, `p = 0.00090`); reasoning tokens **−39.3%** | **Confirmed** | [`proof/t116_textworld_recall/`](proof/t116_textworld_recall/main-report.json) |
| **T-130 / T-132** — Error cards vs. domain checklist (`Cooking`) | 28 fresh worlds (`T-130`) + checklist separation (`T-132`) | `own_sr` **11/20 (55%)** vs. `empty_sr` **2/20 (10%, `p = 0.0059`)**, but `foreign_sr` hit **6/14 (42.9%)** → futility stop; checklist alone reached **5/12 (41.7%)** vs. **4/12 (33.3%)** on the 12 paired worlds (**7/20** overall before futility stop) | **Confound caught** (checklist, not memory) | [`proof/t130_t132_cooking/`](proof/t130_t132_cooking/t130_report.json) |
| **T-76 / T-98** — Token-budget homeostasis vs. shuffled energy | Fresh holdout worlds, reasoning mode (`Qwen3-8B`) | `T-76` saved 28% tokens/step (**690** vs. **957**, `p_holm = 0.042`), but `T-98` showed no advantage over shuffled energy (**732.7** vs. **678.1** gen/turn, `p = 0.7454`; non-critical spend **742.8** vs. **746.5**, hard truncations **0.9%** vs. **8.2%**) | **No advantage** (instruction vs. hard-cap split open) | [`proof/t98_energy_control/`](proof/t98_energy_control/analysis.json) |
| **T-42 / T-118 / T-120** — Valence-based memory selection | 80 fresh worlds (`T-42`) + CPU postmortem (`T-118`/`T-120`) | `affect-va` **47/66 (71.2%)** vs. `random` **50/66 (75.8%, `p = 0.7603`)**; diagnostics revealed 23.75% foreign hits at threshold 0.25 and `va_charge` collinearity with tokens/steps (`ρ = 0.99–1.00`) | **Negative** (diagnostics fixed recall) | Summarized below |
| **T-142** — Memory trust under rule drift (CPU-only) | Held-out half of `T-139` (48 parts × 16 permutations, 17 policies, **0 GPU h**) | `va:global(h=0.0)` `W_C = 0.68750` lost to simple 2-step sliding window `window:global(k=2,h=-0.4)` **`0.69531`** (`G = -0.00781 < +0.05`) and exceeded `near_miss` harm cap (`6.51% > 5%`) | **Falsified on CPU** (0 GPU h spent) | [`proof/t142_memory_trust/`](proof/t142_memory_trust/report.json) |
| **T-54 / T-82 / T-91** — Writing lessons into model weights | OPCD (`T-54`), LoRA (`T-82`), subgoal-fork (`T-91`) on `Qwen3-8B` | OPCD diff `−0.03..+0.04` (`p ≥ 0.49`); LoRA **31/56** vs. **29/56** controls (`p = 0.42 / 0.39`); no decision-point-specific trace | **Negative** (weight-write paused) | Summarized below |
| **T-5 / T-57** — Activation steering & pre-action linear probe | 9 layers of `Qwen3-8B-4bit` (games on `Q4_K_M.gguf`), 220 worlds / 236 attempts (`T-57`) | Steering hurt (`0.45 → 0.35`); best linear probe (layer 10) `eval` ROC AUC **0.5768** vs. stock **0.5279** (`95% CI [-0.0854, +0.1802]`) vs. TF-IDF **0.6041** (`95% CI [-0.1382, +0.0832]`); orthogonal to `T-5` direction (`cos = -0.0051`) | **Negative** (`no_advance`) | [`proof/t57_activation_probe/`](proof/t57_activation_probe/report.json) |
| **T-144** — Within-world trajectory activation probes | 4 decision cuts (`S0, A1, S2, S4`) across repeated attempts of the same world | Protocol specified & frozen; execution in progress | **In progress** | — |

### Quick Local Verification (No GPU or External Packages Required)

Clone this repository and independently recompute the `T-139` exact binomial/Holm p-values (288 games), `T-57` ROC AUCs & 10,000-sample cluster bootstrap (236 attempts), and cross-check all 15 sealed `SHA-256` proof artifacts:

```bash
git clone https://github.com/Larleyt/lifegent-report.git
cd lifegent-report
python3 proof/verify.py
python3 proof/verify.py --self-test
# macOS (on Linux, use: sha256sum -c SHA256SUMS)
(cd proof && shasum -a 256 -c SHA256SUMS)
```

---

## System Architecture & Research Loop

Lifegent is structured around five incrementally testable milestones (`M0`–`M4`), where each stage must demonstrate a measurable effect over its disabled and sham baselines before being integrated into the full loop.

```mermaid
flowchart LR
    X["Experience: win, loss,<br/>prediction error"] --> S["Internal State:<br/>Valence V and Arousal A"]
    E["Homeostatic Energy:<br/>token budget"] --> S
    E --> M
    S --> M["M1 Modulation:<br/>decoding / reasoning effort"]
    S --> I["M2 Interoception:<br/>numeric state percept"]
    S --> C["M3 Consolidation:<br/>memory selection & rule distillation"]
    M --> D["Agent Actions"]
    I --> D
    C --> D
    D --> X
    D -- "token spend /<br/>episode reward" --> E
```

| Milestone | Scope | Primary Implementation & Infrastructure |
|---|---|---|
| **M0 — Foundation** | Agent loop, deterministic worlds (`TextWorld`, `RuleWorld`), SQLite episode archive, KV-cache, eval harness | 21 core Python modules, 106 experiment/ops scripts, 2,912 automated tests |
| **M1 — Valence & Modulation** | Numeric state `(V, A)` with exponential decay, activation steering (`T-5`), residual-stream outcome probes (`T-57`, `T-144`) | Mutation-tested core (`affect.py`: **201/201** mutants killed via `mutmut`) |
| **M2 — Interoception** | Injecting raw numeric readings (`V`, `A`, energy) without emotional words (`T-6`, `T-76`) | Paired A/B against shuffled-number controls |
| **M3 — Consolidation** | Episodic card recall (`T-114`, `T-116`), nightly rule distillation (`T-134`–`T-139`), valence selection (`T-42`, `T-140`), memory-trust switching (`T-142`), weight-write LoRA/OPCD (`T-54`, `T-82`) | Hybrid local stack: Apple Silicon (`MLX`) + dedicated local RTX GPU (`llama.cpp` / `llama-server`, QLoRA, strict GPU wall-clock budgets & server-stop receipts) |
| **M4 — Stakes** | Homeostatic token budget depleted per generated token and replenished on verified wins (`T-8`, `T-76`, `T-98`) | Shuffled-energy control isolated framing vs. feedback |

---

## Methodology & Engineering Discipline

Most LLM agent demos fail silently due to prompt leakage, post-hoc metric selection, or missing baselines. Lifegent enforces a research-lab protocol on every experiment:

1. **Pre-registration before model calls:** Hypotheses, acceptance thresholds, sample sizes, and statistical power / minimum detectable effect (`MDE`) are written and hashed (`plan.json` + `SHA-256`) before running inference.
2. **Strict `dev` / `holdout` isolation:** Tuning happens on `dev` worlds; final confirmation runs on unseen holdout worlds verified for zero seed and canonical-content overlap.
3. **Matched-seed paired A/B + sham controls:** Every positive hypothesis is tested against both an empty baseline (`none` / `no_rules`) and an active sham (`foreign_card`, `foreign_rules`, `shuffled` readings, or a simpler statistical detector) under identical generation seeds.
4. **Multiple-testing correction & early futility stopping:** Exact binomial sign tests with Holm–Bonferroni correction, 10,000-sample world-clustered bootstraps, and deterministic futility stops that halt runs as soon as significance becomes mathematically unreachable—saving dozens of GPU hours.
5. **Byte-identical CPU reproducibility:** Every run produces a `report` CLI that recomputes all metrics and verdicts strictly from saved logs and SQLite archives on CPU without touching the model, verified via `SHA-256` manifests.
6. **Software engineering gates:** Every task in the private repo passes a single-pass gate runner (`ruff`, `import-linter`, `xenon` complexity caps, `diff-cover`, backlog integrity checks, `pytest` with `2,912` tests, and `mutmut` mutation testing on `affect.py`).

---

## Confirmed Positive Results

### 1. Autonomous Nightly Rule Distillation in `RuleWorld` (`T-133` → `T-137` → `T-139`)

**Why we built `RuleWorld`:** Standard text-adventure benchmarks leak world priors from LLM pretraining and blur procedural guidance with episodic memory. `RuleWorld` is a procedural hidden-rule benchmark where parts have four equal-status attributes (`material`, `marking`, `section`, `load`), six hidden rules require non-standard procedures (`triggered`), and carefully matched decoy parts (`near_miss`) punish overgeneralized rules. Actions are constrained via GBNF grammar. Calibration (`T-133`) confirmed zero pretraining leakage (**0/12** base wins on `triggered`, **6/6** on `routine`, **24/24** oracle).

**The engineering arc from failure to confirmation:**

```mermaid
flowchart TB
    A["T-134 Naive LLM Distill: 9/24 (37.5%) — patch erosion overwrote 5 rules into 1"] --> B["T-136 Anti-Erosion + CPU Checks: 2/24 (8.3%) — valid condition AST, broken free-text trigger"]
    B --> C["T-137 Deterministic Render: 19/24 (79.2%) — render rules directly from condition AST"]
    C --> D["T-139 Fresh Ruleset Confirm: 87/96 (90.6%) — p_holm = 9.71e-7 vs empty, near_miss 24/24"]
```

- **Diagnosing `T-134`:** `Qwen3-8B` held 100% valid JSON and initially inferred 3/6 rules, but **patch erosion** caused it to overwrite the same rule ID `R1` five times (`add=1, update=5 → 1 active rule`), collapsing `near_miss` to 1/6.
- **Fixing `T-136` → `T-137`:** Adding `fix_signature`-keyed anti-erosion and CPU consistency checks eliminated erosion (`add=6, update=0`), but `Qwen3-8B` copied action strings into the free-text `trigger` field (`2/24`). Replacing free-text rendering with a deterministic `format_condition(entry.condition)` renderer immediately jumped performance on the *exact same distilled bank* from **2/24** to **19/24** (`T-137`) with 24/24 execution fidelity.
- **Independent confirmation (`T-139`, fresh ruleset `13901`):** Day 0 collected 30 encounters (43 games, 13 failure→retry pairs); `Qwen3-8B` distilled 6 rules autonomously; evaluation ran 96 unseen parts × 3 arms (**288 games**, 0 technical errors, verified byte-identically offline).

| Condition (`T-139`) | Total Wins | `triggered` (48) | `near_miss` (24) | `routine` (24) | Paired vs. Learned (`n10 : n01`) | Exact `p_holm` |
|---|---:|---:|---:|---:|---:|---:|
| **Learned rules (own bank)** | **87/96 (90.6%)** | **39/48** | **24/24** | **24/24** | — | — |
| **No rules (empty block)** | 59/96 (61.5%) | 11/48 | 24/24 | 24/24 | **32 : 4** (`+28`) | **`9.71 × 10⁻⁷`** |
| **Adapted foreign rules (sham)** | 28/96 (29.2%) | 1/48 | 11/24 | 16/24 | **59 : 0** (`+59`) | **`3.47 × 10⁻¹⁸`** |

<details>
<summary>Inspect the exact 6 rules distilled by Qwen3-8B in T-139 (plus honest postmortem of R3)</summary>

Verbatim rendered bank from [`proof/t139_ruleworld_confirm/banks.json`](proof/t139_ruleworld_confirm/banks.json):

```text
Learned rules of this world:
1. If load > 29 and section is A: apply rivet -> prepare coat -> run assemble.
2. If marking is gray: apply torch -> run assemble.
3. If material is steel: prepare anneal -> apply rivet -> run assemble.
4. If marking is yellow and section is C: prepare prime -> apply rivet -> run assemble.
5. If material is brass: run assemble.
6. If material is ceramic and marking is red and load > 38 and section is B: split -> apply rivet -> run assemble.
In all other cases, extra prepare, split, or tool substitution damages the part: follow the standard procedure.
```

**Honest failure analysis:** All four paired losses where `no_rules` beat `learned_rules` came from over-narrow conditions due to sparse Day-0 coverage. Rendered rule 6 (bank ID `R6`, engine template 3) had only *one* contrastive training pair (`red ceramic, section B, load=44`), so the distiller conjoined all four visible attributes and missed all 8 template-3 triggers (`0/8`), while engine templates 1, 2, 5, and 6 scored **8/8** and template 4 scored **7/8** (missing a single part at `load=28` vs. learned threshold `load > 29`).

</details>

### 2. Episodic Card Recall on Fresh TextWorld Worlds (`T-114` → `T-116`)

On **50 fresh TextWorld worlds** (`300` evaluation episodes across 25 world pairs × 2 repeats, free-text `raw` interface, `Qwen3-8B` with reasoning, [`proof/t116_textworld_recall/main-report.json`](proof/t116_textworld_recall/main-report.json)), standard episodic card retrieval (`episode_card`) beat both controls while simultaneously reducing reasoning compute:

| Arm (`T-116`) | Win Rate | Mean SPL | Mean Steps | Total Reasoning Tokens | Paired Diff vs. `relevant` (95% LCB, `p`) |
|---|---:|---:|---:|---:|---|
| **`relevant` (standard recall)** | **72/100 (72%)** | **0.609** | **9.42** | **612,721** | — |
| **`none` (no memory)** | 47/100 (47%) | 0.332 | 12.14 | 1,009,804 | **`+25 pp`** (LCB `+16 pp`, `p = 0.00035`) |
| **`foreign_card` (matched-size sham)** | 52/100 (52%) | 0.346 | 12.17 | 939,907 | **`+20 pp`** (LCB `+12 pp`, `p = 0.00090`) |

Beyond the `+25 pp` win-rate gain, relevant memory cut total reasoning tokens by **39.3%** (`612,721` vs. `1,009,804`), reduced mean episode length (`9.42` vs. `12.14` steps across all episodes), and nearly doubled path efficiency (`Mean SPL 0.609` vs. `0.332`).

---

## What Sham Controls Caught (Valuable Negative Results)

In agent research, **killing plausible-looking illusions early** is often more valuable than chasing noisy gains. Five hypotheses were falsified cleanly by matched controls:

1. **Cooking Domain — Procedural Checklist Masquerading as Episodic Memory (`T-122` → `T-130` → `T-132`):**
   Structured failure cards + `state_reminder` lifted fresh-world Cooking win rates from **2/20 (10.0%)** to **11/20 (55.0%, `p = 0.0059`)** in [`T-130`](proof/t130_t132_cooking/t130_report.json). Without a sham control, this would have looked like a massive episodic-memory win. However, the **`foreign_sr` sham arm won 6/14 (42.9%)**, triggering a deterministic futility stop (`best_p = 0.0898 > 0.05`). Follow-up [`T-132`](proof/t130_t132_cooking/t132_report.json) extracted the shared domain checklist into all arms and proved the checklist alone produced **5/12 (41.7%)** vs. **4/12 (33.3%)** on the 12 paired worlds (**7/20** overall for `own_cl_sr` before futility stop). The Cooking card line was closed without tuning.
2. **Token-Budget Homeostasis vs. Shuffled Energy (`T-76` → `T-98`):**
   In `T-76`, showing remaining token energy reduced generation from `957` to `690` tokens/step (`p_holm = 0.042`). When [`T-98`](proof/t98_energy_control/analysis.json) replaced true energy readings with shuffled values under the same budget rule, truthful energy showed no token-saving advantage (**732.7** vs. **678.1** gen/turn, `p = 0.7454`). Non-critical step spend was nearly identical (**742.8** vs. **746.5** tokens/turn), while shuffled savings were driven by hard budget truncations in deep deficit (**8.2%** vs. **0.9%** of turns), leaving the separate contribution of instruction framing vs. hard caps open.
3. **Writing Lessons Into Model Weights (`T-54`, `T-82`, `T-91`):**
   On `Qwen3-8B`, both OPCD (`T-54`, diff `−0.03..+0.04`, `p ≥ 0.49`) and LoRA rule-writing (`T-82`, **31/56** optimal episodes vs. **29/56** for both controls, `p = 0.42 / 0.39`) failed to beat null controls. Fork diagnostics (`T-91`) showed no decision-point-specific trace worth writing into weights; the weight-write branch was paused.
4. **Why `V/A` Failed Memory Selection and Drift Detection (`T-42`, `T-118`, `T-120`, `T-142`):**
   - In an 80-world confirmation (`T-42`), `affect-va` memory selection lost to `random` (**47/66 = 71.2%** vs. **50/66 = 75.8%**, `p = 0.7603`). Offline CPU diagnostics (`T-118`, `T-120`) revealed two root causes: (a) similarity threshold `0.25` leaked **23.75% foreign cards** (raising to `0.45` eliminated foreign hits to `0/160` while keeping `24/24` own hits), and (b) `va_charge` was collinear with raw episode length/tokens (`ρ = 0.993–1.000`), adding no independent affective signal.
   - In [`T-142`](proof/t142_memory_trust/report.json) (switching memory trust when world rules change), a **CPU-only evaluation (0 GPU hours)** across 17 policies on the held-out half of `T-139` showed recursive `va:global(h=0.0)` (`W_C = 0.68750`) beat shuffled-link (`L = +0.02214`) and local transfer (`J = +0.01318`), but **lost to a simple 2-step global sliding window `window:global(k=2,h=-0.4)` (`W_C = 0.69531`, `G = -0.00781 < +0.05`)** and exceeded the `near_miss` harm cap (`N_loss = 6.51% > 5%`). The hypothesis was rejected before spending a single GPU second.
5. **Activation Steering & Pre-Action Linear Probes (`T-5`, `T-57`, active `T-144`):**
   - Direct residual-stream steering (`T-5`) degraded win rate (`0.45 → 0.35`).
   - In [`T-57`](proof/t57_activation_probe/report.json), linear probes trained across 9 layers of `mlx-community/Qwen3-8B-4bit` on **220 unique TextWorld worlds (236 attempts)** (games played on `Qwen3-8B-Q4_K_M.gguf`, activations extracted on `Qwen3-8B-4bit`) before the first action achieved best `eval` ROC AUC **`0.5768`** (layer 10), failing to beat either stock self-prediction (**`0.5279`**, `95% CI [-0.0854, +0.1802]`) or a simple visible-text TF-IDF classifier (**`0.6041`**, `95% CI [-0.1382, +0.0832]`). On layer 18, the outcome probe was orthogonal to the `T-5` valence direction (`cos = -0.0051`).
   - **Active next step (`T-144`):** Rather than predicting difficulty *across* worlds before acting, `T-144` tests whether residual-stream probes beat visible-history baselines *within the same world across repeated attempts* at four trajectory cuts (`S0, A1, S2, S4`).

<details>
<summary>Deep dive: T-142 top policy leaderboard & T-57 9-layer stability table</summary>

**T-142 — Top policies on held-out half of T-139 (48 parts × 16 permutations, 0 GPU hours):**

| Policy | `W_C` (Rule Drift) | `W_S` (Stable) | `W_I` (Inverse) | Role |
|---|---:|---:|---:|---|
| **`window:global(k=2,h=-0.4)`** | **0.69531** | 0.86849 | **0.68799** | Best direct detector (`D`), engineering candidate for `T-143` |
| `ewma:global(alpha=0.5,h=-0.4)` | 0.69417 | 0.86849 | 0.68567 | Simple EWMA baseline |
| `two_ewma:global(0.125,0.75,h=-0.2)` | 0.69084 | 0.86849 | 0.67943 | Dual-rate EWMA |
| **`va:global(h=0.0)`** | **0.68750** | 0.87370 | 0.67432 | Recursive V/A candidate (`G = -0.00781`, `cpu_failed`) |
| `always_bank:fixed` | 0.68685 | 0.87500 | 0.68685 | Static memory baseline |
| `always_no_bank:fixed` | 0.56250 | 0.56250 | 0.56250 | No-memory floor |

**T-57 — Pre-action linear probe across 9 layers of `Qwen3-8B-4bit` (`eval` TF-IDF baseline = `0.6041`):**

| Layer | Norm | `C` | `dev` CV AUC | `eval` AUC (descriptive) |
|---:|---|---:|---:|---:|
| 6 | `l2` | `1.0` | 0.6410 | 0.5434 |
| **10** (selected on `dev`) | `standard` | `0.001` | **0.6484** | **0.5768** |
| 14 | `l2` | `10.0` | 0.6314 | 0.5504 |
| 18 (`cos` with `T-5` = `-0.0051`) | `l2` | `10.0` | 0.5981 | 0.5630 |
| 22 | `l2` | `1.0` | 0.5297 | 0.5328 |
| 26 | `l2` | `0.1` | 0.5626 | 0.5311 |
| 30 | `center` | `10.0` | 0.6343 | 0.5120 |
| 34 | `l2` | `0.0001` | 0.5829 | 0.5452 |
| 35 | `center` | `10.0` | 0.6220 | 0.5196 |

</details>

---

## Practical Value & Applied Direction (`T-143`)

While Lifegent started as a foundational study of functional affect, its experiments surfaced a concrete production failure mode affecting modern coding agents (Claude Code, Cursor, Copilot Memory, Devin-style persistent rules):

- **Rules overgeneralize onto `near_miss` cases:** A rule written after fixing one bug (e.g., *"rewrite migration files on schema changes"*) silently breaks adjacent valid cases unless tested explicitly against `near_miss` decoys (`T-134`, `T-139`).
- **Memory silently decays under drift:** When APIs or conventions change, stale rules drop performance from `90.6%` to `29.2%` (`T-139` `foreign_rules`), and a **simple 2-step sliding window (`window:global(k=2, h=-0.4)`)** detects drift better than complex state recursion (`T-142`).
- **Prompt scaffolding mimics memory gains:** Without a matched `foreign` sham control, teams misattribute generic checklist improvements to episodic memory (`T-130` / `T-132`).

This directly motivated **`T-143`**—an applied discovery track evaluating a **reproducible memory-change audit tool for coding-agent teams**: given a single proposed rule edit in a repository with executable tests, run paired before/after evaluations across positive cases and `near_miss` exclusions, and emit a deterministic diff report with wins, regressions, token cost, and exact reproduction commands.

---

## What We Do Not Claim

- **Single model family:** All confirmed runs used local `Qwen3-8B` (MLX 4-bit and GGUF Q4_K_M; note `T-57` evaluated archived `Q4_K_M.gguf` games using `MLX 4-bit` activations, which `T-144` eliminates by playing and probing on one backend). Transfer to frontier API models and multi-file coding repositories is not yet proven.
- **No full-loop claim yet:** Working individual components (`T-116` recall, `T-139` rule distillation) do not prove that a closed `M1–M4` affective loop beats simpler controls; full-loop validation (`T-43`) remains gated on a positive selection/feedback mechanism.
- **No sentience or emotion claims:** All state variables are deterministic floats.
- **Private main repository:** The full development repository (`1,010` commits, raw SQLite archives, local hardware configs) remains private; full public code sanitization is tracked separately under `T-97`.

---

## Verification Guide & Proof Bundle

```text
proof/
├── README.md                          # Proof bundle guide
├── SHA256SUMS                         # SHA-256 manifest for all 15 sealed artifacts
├── verify.py                          # Zero-dependency Python 3.10+ offline verifier
├── t139_ruleworld_confirm/            # 288 games (eval.jsonl), learned/foreign banks, report.json
├── t116_textworld_recall/             # 300-episode TextWorld recall report & diagnostics
├── t130_t132_cooking/                 # Cooking futility stop & checklist separation reports
├── t98_energy_control/                # Shuffled-energy control analysis.json
├── t142_memory_trust/                 # CPU-only 17-policy drift report, frozen params, decisions
└── t57_activation_probe/              # 236-attempt predictions.csv, report.json, secondary.json
```

Sample output of `python3 proof/verify.py` (shown with `numpy` installed for `numpy-exact` bootstrap reproduction; environments without `numpy` print `stdlib-fallback` with identical point estimates and Monte Carlo CI endpoints within `±0.015`):

```text
[PASS] SHA256SUMS: 15/15 files verified
[PASS] T-139 RuleWorld confirm (288 games recomputed): learned 87/96 vs no_rules 59/96 (p_holm=9.708e-07) vs foreign 28/96 (p_holm=3.469e-18); near_miss 24/24
[PASS] T-116 TextWorld recall (300 episodes + diagnostics): relevant 72/100 vs none 47/100 vs foreign 52/100; SPL 0.609 vs 0.332; reasoning tokens -39.3%
[PASS] T-57 Activation probe (236 attempts recomputed, numpy-exact): probe AUC 0.5768 vs stock 0.5279 (95% CI [-0.0854, +0.1802]) vs TF-IDF 0.6041 (95% CI [-0.1382, +0.0832]); cos(T-5 L18)=-0.0051 -> no_advance
[PASS] T-142 Memory trust CPU-only (0 GPU h, 16 controls): va:global W_C=0.68750 vs window:global(k=2,h=-0.4) W_C=0.69531 (G=-0.00781 < +0.05, N_loss=0.06510 > 0.05) -> cpu_failed
[PASS] T-130/T-132 Cooking separation (recomputed from per_world_losses): own_sr 11/20 vs empty_sr 2/20 (p=0.005859) vs foreign_sr 6/14 (futility_stopped); T-132 paired 12w checklist 5/12 vs episodic 4/12 (7/20 overall) -> pilot_positive=False
[PASS] T-98 Energy shuffled control: real 732.7 vs shuffled 678.1 gen/turn (non-crit 742.8 vs 746.5, p=0.7454) -> no advantage
ALL PROOF CHECKS PASSED.
```

See [`proof/README.md`](proof/README.md) for full checksum and mutation-test (`--self-test`) details.
