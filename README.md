# Lifegent — Can a Local LLM Agent Learn From Its Own State and Mistakes?

**An empirical research report on functional affect, self-distilled memory, and placebo-controlled evaluations**

`Independent Research Project` · `Aug–Dec 2026` · `Local Qwen3-8B (Apple Silicon MLX & RTX GPU)` · `1,010 commits` · `129 closed tasks` · `175 audit records` · `2,912 automated tests`

---

## The Idea

An ordinary LLM agent has no sense of how a run is going. It solves a task, gets an answer, and immediately forgets everything. **Lifegent** asks a simple, testable question: *what happens if we give a local AI agent a tiny internal state—two ordinary numbers tracking how well things are going and how eventful the run is, plus a token "energy" meter—and let it turn its own past mistakes into reusable rules?*

Instead of judging results by vibes or cherry-picked screenshots, Lifegent enforces one strict rule: **a mechanism only counts if it beats both a plain agent and a placebo ("sham control")**—such as feeding the agent fake random numbers or someone else's memory—on brand-new tasks it never saw during tuning.

> **No hype:** Terms like *functional affect*, *valence*, and *interoception* are strictly names for numeric variables in Python, not emotions, consciousness, or sentience. Safety stop-lines (short-lived, quickly decaying negative values; zero link between negative state and shutdown) were written before the very first run.

### Results at a Glance

Both confirmed wins and honest dead ends live in the same table. Every artifact linked to `proof/` is `SHA-256`-verified offline on CPU with zero external packages, with raw-record recomputation for RuleWorld, the hidden-layer probe, and the Cooking experiments.

| Experiment | What We Tested | What Happened | Verdict | Proof |
|---|---|---|---|---|
| **Autonomous nightly rule learning** (`RuleWorld`) | Can a local 8B model distill general rules from its own Day-0 failures and apply them to 96 unseen parts (288 games)? | Learned rules won **87/96 (90.6%)** vs. **59/96 (61.5%)** with no rules (`p_holm = 9.71 × 10⁻⁷`) and **28/96 (29.2%)** with adapted foreign rules (`p_holm = 3.47 × 10⁻¹⁸`); **24/24** on look-alike traps | **Confirmed** | [`proof/ruleworld_confirm/`](proof/ruleworld_confirm/report.json) |
| **Episodic memory cards** (`TextWorld`) | Does retrieving a short card from a past win help on 50 fresh treasure-hunt worlds (300 episodes)? | Relevant memory won **72/100** vs. **47/100** with no memory (`+25 percentage points (pp)`, `p = 0.00035`) and **52/100** with a foreign card (`+20 pp`, `p = 0.00090`), while cutting reasoning tokens by **39.3%** | **Confirmed** | [`proof/textworld_recall/`](proof/textworld_recall/main-report.json) |
| **Cooking error cards vs. checklist** (`TextWorld Cooking`) | Do structured failure cards beat a generic domain checklist on 28 fresh cooking worlds? | Own error cards jumped to **11/20 (55%)** vs. **2/20 (10%)** empty (`p = 0.0059`), *but* someone else's card won **6/14 (42.9%)** → early stop; a plain checklist alone scored **5/12 (41.7%)** vs. **4/12 (33.3%)** on the 12 paired worlds (**7/20** overall) | **Placebo caught a confound** (checklist, not memory) | [`proof/cooking_checklist/`](proof/cooking_checklist/error_cards_report.json) |
| **Token-budget "energy" meter** (`TextWorld`) | Does showing remaining token energy make the model think more concisely than random readings? | Initial test saved 28% tokens/step (**690** vs. **957**, `p_holm = 0.042`), *but* shuffled random readings showed no advantage for real energy (**732.7** vs. **678.1** tokens/turn, `p = 0.7454`; normal-turn spend **742.8** vs. **746.5**, hard caps **0.9%** vs. **8.2%**) | **No advantage** (prompt vs. hard-cap split open) | [`proof/energy_control/`](proof/energy_control/analysis.json) |
| **Valence-based memory selection** (`TextWorld`) | Does ranking saved memories by valence/arousal beat picking memories at random (80 fresh worlds)? | Affect-ranked selection lost to random (**47/66 = 71.2%** vs. **50/66 = 75.8%**, `p = 0.7603`); offline diagnostics revealed 23.75% wrong-world cards at threshold 0.25 and a score that simply mirrored episode length (rank correlation `ρ = 0.99–1.00`) | **Negative** (diagnostics fixed retrieval) | Summarized below |
| **Detecting stale rules under drift** (`RuleWorld`, CPU-only) | When world rules silently change, does recursive valence/arousal beat a simple moving window (17 policies, **0 GPU hours**)? | Recursive valence/arousal (**68.75%**) lost to a simple 2-step sliding window (**69.53%**, gap `−0.78 pp` vs. `+5 pp` target) and caused **6.51%** harm on look-alike traps (above the 5% cap) | **Falsified on CPU** (0 GPU hours spent) | [`proof/memory_drift/`](proof/memory_drift/report.json) |
| **Writing lessons into model weights** (`LoRA` & `OPCD`) | Can fine-tuning small weight adapters bake learned rules permanently into `Qwen3-8B`? | Online distillation (`OPCD`) moved scores by `−0.03..+0.04` (`p ≥ 0.49`); `LoRA` won **31/56** vs. **29/56** for controls (`p = 0.42 / 0.39`); no decision-specific trace found | **Negative** (weight updates paused) | Summarized below |
| **Steering & reading hidden layers** (`TextWorld`) | Can nudging hidden activations or training a linear classifier across 9 layers predict outcomes before the first move (220 worlds / 236 attempts)? | Steering without reasoning mode hurt on tuning worlds (**0.45 → 0.35**; untested with reasoning mode); best hidden-layer probe scored **0.5768** ROC AUC—numerically above the model's own guess (**0.5279**) but not statistically significant (`+0.049`, `95% CI [-0.0854, +0.1802]` crosses zero), and behind a basic bag-of-words text classifier (**0.6041**, `95% CI [-0.1382, +0.0832]`) | **Negative** (no advance) | [`proof/activation_probe/`](proof/activation_probe/report.json) |
| **Within-world trajectory probes** (`TextWorld`) | Do hidden layers separate winning vs. losing attempts *of the exact same world* as the game unfolds (4 checkpoints)? | Protocol locked; experiment underway | **In progress** | — |

### Verify the Proof Bundle Locally (Seconds, No GPU Needed)

```bash
git clone https://github.com/Larleyt/lifegent-report.git
cd lifegent-report
python3 proof/verify.py
python3 proof/verify.py --self-test
# macOS (on Linux, use: sha256sum -c SHA256SUMS)
(cd proof && shasum -a 256 -c SHA256SUMS)
```

---

## The Test Worlds: What the Agent Actually Plays

Before diving into numbers, it helps to picture what the agent actually sees on screen.

All main experiments run a single open-weights local model—**`Qwen3-8B`**—on Apple Silicon (`MLX`) and a local RTX GPU (`llama.cpp` / `llama-server`). Instead of asking another LLM to grade answers, every task runs inside a **deterministic game engine**: the engine reads the agent's text command, updates the world, and returns an objective win or loss.

We use three text environments, each designed to test a different skill:

### 1. TextWorld Treasure Hunts
Procedurally generated text adventures with rooms, locked doors, keys, containers, and items. On each turn the agent reads a room description and replies with one command—such as `go north`, `unlock chest with rusty key`, or `take golden coin`. In reasoning mode, the model thinks step by step before outputting its command.

### 2. TextWorld Cooking
Text-based kitchen quests where the agent reads a recipe, finds ingredients across rooms, prepares them (chop, dice, fry, roast, grill), and cooks a meal. Unlike treasure hunts, mistakes are unforgiving: overheating an already-cooked ingredient or eating it raw immediately ends the game in a loss.

### 3. RuleWorld — A Custom Factory-Floor Benchmark
Standard text adventures have a subtle flaw: an LLM already knows from pretraining that keys open doors and ovens burn food. To test **pure learning from experience**, we built **RuleWorld**—a simulated assembly line with zero pretraining leakage.

On each episode, the agent receives an industrial part described by four plain attributes—for example:
> *"Part: steel, yellow marking, load 52, section C."*

For ordinary parts, a default two-step procedure works (`apply rivet → run assemble`). However, each world defines **six hidden shop-floor rules** (for instance: *steel parts must be annealed first*, *gray-marked parts require a torch instead of a rivet*, *parts with load above 43 must be split first*, *brass parts skip the tool altogether*). Outputs are constrained to valid game commands via a grammar (`GBNF`), so we measure decision-making rather than formatting typos.

Every test part belongs to one of three categories:
- **Special-rule parts (`triggered`):** A hidden rule applies. Following the default procedure breaks the part.
- **Look-alike traps (`near_miss`):** Almost identical to a special-rule part, except the one decisive attribute misses the rule (for example, `load = 42` instead of `> 43`, or yellow marking in section `B` instead of `C`). Applying the special rule here **destroys the part**. This specifically catches agents that overgeneralize from a single failure (*"always split ceramic parts!"*).
- **Ordinary parts (`routine`):** No hidden rules apply; the default procedure succeeds.

**How learning works:** On Day 0, the agent faces 30 parts cold (base win rate on special-rule parts: **0/12**, confirming zero pretraining leakage, while an oracle with the rules scores **24/24**). Whenever it breaks a part, it gets one retry where it can run an expensive `probe` diagnostic to see the safe command sequence. Overnight, the model reviews its own Day-0 failures and writes a compact rule sheet—then on Day 1, it is graded on **96 brand-new parts** with no retries.

---

## How the System Works

Lifegent connects five building blocks into a closed feedback loop. Each stage is tested on its own before we ever try wiring them together:

```mermaid
flowchart LR
    X["Experience: win, loss,<br/>prediction error"] --> S["Internal State:<br/>Valence V and Arousal A"]
    E["Token Energy:<br/>remaining budget"] --> S
    E --> M
    S --> M["Modulation:<br/>how hard the agent thinks"]
    S --> I["Self-Monitoring:<br/>agent sees its own numbers"]
    S --> C["Memory & Sleep:<br/>what to save and generalize"]
    M --> D["Agent Actions"]
    I --> D
    C --> D
    D --> X
    D -- "tokens spent /<br/>wins earned" --> E
```

| Stage | What It Does | Status & Key Finding |
|---|---|---|
| **1. Foundation** | Agent loop, deterministic worlds (`TextWorld`, `RuleWorld`), SQLite episode archive, offline replay & eval harness | Built: 21 core Python modules, 106 experiment scripts, 2,912 automated tests |
| **2. State & Modulation** | Tracks numeric state `(V, A)` with exponential decay; tests steering and hidden-layer outcome probes | Core state module (`affect.py`) verified with mutation testing (**201/201** injected bugs caught); steering and pre-action probes negative; trajectory probes in progress |
| **3. Self-Monitoring (Interoception)** | Shows the agent raw numeric readings (`V`, `A`) before each turn without emotional words | Early positive signal on tuning worlds, inconclusive on fresh reasoning worlds; paired against random-number placebos |
| **4. Memory & Consolidation** | Retrieves episodic cards from past wins, distills nightly rules from failures, tests valence-based selection, drift detection, and weight updates (`LoRA`/`OPCD`) | **Confirmed wins** for episodic recall (`TextWorld`) and nightly rule distillation (`RuleWorld`); valence selection, drift recursion, and weight updates did not beat simpler baselines |
| **5. Resource Stakes (Energy)** | Gives the agent a token budget spent per generated token and replenished on verified wins | Shuffled-energy placebo showed no advantage for truthful readings over random ones |

<details>
<summary>Plain-English definitions: Valence & Arousal, Self-Monitoring, and Token Energy</summary>

- **Valence (`V ∈ [−1, 1]`) and Arousal (`A ∈ [0, 1]`):** Just two floats in code. **Valence** tracks whether things are going well or poorly—rising on wins and positive surprises, falling on losses and energy drain. **Arousal** tracks how eventful the run is, rising on any notable event. Both decay smoothly back toward zero with a 2-hour half-life.
- **Self-Monitoring (Interoception):** In biology, interoception is sensing internal body state (hunger, fatigue). Here, it is a single plain line prepended before each turn—e.g. `[interoception] valence=-0.20, arousal=+0.40`—strictly numbers, with no emotional words like "anxious" that might trigger roleplay.
- **Token Energy (Homeostasis):** A numeric fuel tank of tokens. Every token the agent generates drains it; winning an episode refills it. When energy drops below 25%, the per-turn token cap gradually tightens (down to a floor of 32 tokens).

</details>

---

## How We Test (Research Discipline)

AI agent projects are notoriously easy to fool yourself with. Six engineering habits keep Lifegent honest:

1. **Lock the rules before touching the model:** Every experiment's hypothesis, sample size, statistical power, and pass/fail threshold are written and hashed (`SHA-256`) before inference begins.
2. **Always test on unseen worlds:** Settings are tuned on a development split (`dev`); final verdicts come strictly from fresh holdout worlds checked for zero seed or content overlap.
3. **Never trust an A/B without a placebo:** Every feature is tested against both an empty baseline (*no memory / no state*) and a matched placebo (*someone else's memory, shuffled random readings, or a simpler heuristic*) using identical random seeds.
4. **Correct for multiple tests and stop hopeless runs early:** We use exact sign tests with Holm–Bonferroni multiple-test correction, 10,000-sample world-clustered bootstraps, and deterministic early stopping (*futility stop*) that halts an experiment the moment a statistically significant win becomes mathematically impossible—saving dozens of GPU hours.
5. **Reproduce every report offline on CPU:** Every experiment ships a command that recomputes metrics from saved logs without touching the model, verified against `SHA-256` checksums.
6. **Production-grade code gates:** The full codebase runs `2,912` automated tests plus static checks (`ruff`, `import-linter`, `xenon`, `diff-cover`) and mutation testing (`mutmut`) on the core state math (**201/201** injected bugs caught).

<details>
<summary>Glossary: ML & statistics terms used in this report</summary>

- **`p_holm` (Holm–Bonferroni adjusted p-value):** The probability of seeing a difference this large by pure chance, tightened to account for running multiple comparisons at once. Our pass threshold is `< 0.05`.
- **SPL (Success weighted by Path Length):** Win rate penalized for detours—winning in the minimum number of steps scores `1.0`, winning in twice as many steps scores `0.5`, and losing scores `0.0`.
- **95% LCB (Lower Confidence Bound):** The conservative bottom edge of a 95% confidence interval. Requiring `LCB > 0` means even the pessimistic estimate of the gain is still positive.
- **Look-alike traps (`near_miss`):** Test parts engineered to resemble a special-rule part while missing the one decisive condition; applying the rule breaks them.
- **ROC AUC:** How well a classifier ranks wins above losses (`0.50` = coin flip, `1.00` = perfect separation).
- **TF-IDF:** A classic, fast bag-of-words text baseline that weighs words by how distinctive they are—no neural network required.
- **LoRA & OPCD:** Weight-update methods that fine-tune small adapter matrices (`LoRA`) or distill prompt lessons into weights (`OPCD`) so knowledge persists without staying in the prompt.
- **GBNF grammar:** A decoding constraint in `llama.cpp` that forces the model's final output to match valid game command syntax.
- **Activation steering:** Adding a vector directly to the model's internal hidden numbers during generation to nudge its behavior.
- **Linear probe:** A simple logistic-regression classifier trained on the model's internal hidden-layer vectors to test whether the model already "knows" an outcome internally.
- **Mutation testing (`mutmut`):** Automatically injecting small bugs (mutants) into code and checking whether the test suite catches every single one.

</details>

---

## What Worked (Confirmed Wins)

### 1. Teaching a Local 8B Model to Write Its Own Rules (`RuleWorld`)

Getting an 8-billion-parameter model to learn general rules from its own mistakes—without overgeneralizing onto look-alike traps—took three concrete engineering iterations before independent confirmation:

```mermaid
flowchart TB
    A["Iteration 1 — Naive LLM Rule Writing: 9/24 (37.5%)<br/>Model overwrote Rule #1 five times instead of adding new rules"] --> B["Iteration 2 — Anti-Overwrite + CPU Checks: 2/24 (8.3%)<br/>Structured conditions valid, but model mangled the free-text trigger"]
    B --> C["Iteration 3 — Deterministic Rule Rendering: 19/24 (79.2%)<br/>Rendered text directly from validated condition fields (same bank)"]
    C --> D["Fresh Ruleset Confirmation: 87/96 (90.6%)<br/>p_holm = 9.71e-7 vs empty · 24/24 on look-alike traps (0 regression)"]
```

- **What broke first:** On our first attempt, `Qwen3-8B` followed the JSON schema 100% of the time and actually discovered 3 of 6 rules—but then **overwrote Rule #1 five times in a row**, erasing its own work and leaving one overly broad threshold that wrecked look-alike traps (`1/6`).
- **The sneaky second bug:** Adding overwrite protection (keying rules by their fix sequence) plus CPU consistency checks preserved all 6 rules—yet win rate collapsed to **2/24**. Inspection showed the model had filled the structured condition fields accurately, but pasted action commands into the free-text trigger description.
- **The fix:** Rendering the rule text deterministically from the validated structured fields—without rerunning training—immediately jumped the *exact same rule bank* from **2/24** to **19/24**, with 24/24 execution accuracy.
- **Independent confirmation on a brand-new ruleset:** Day 0 ran 30 encounters (43 games, 13 failure→retry pairs). `Qwen3-8B` distilled 6 rules autonomously, then faced **96 unseen parts × 3 conditions (288 games)** with zero technical errors:

| Condition (RuleWorld Confirmation) | Total Wins | Special-Rule Parts (`triggered`, 48) | Look-Alike Traps (`near_miss`, 24) | Ordinary Parts (`routine`, 24) | Paired vs. Learned (`wins : losses`) | Adjusted `p_holm` |
|---|---:|---:|---:|---:|---:|---:|
| **Own learned rules** | **87/96 (90.6%)** | **39/48** | **24/24** | **24/24** | — | — |
| **No rules (empty prompt)** | 59/96 (61.5%) | 11/48 | 24/24 | 24/24 | **32 : 4** (`+28`) | **`9.71 × 10⁻⁷`** |
| **Adapted foreign rules (placebo)** | 28/96 (29.2%) | 1/48 | 11/24 | 16/24 | **59 : 0** (`+59`) | **`3.47 × 10⁻¹⁸`** |

<details>
<summary>Read the exact 6 rules Qwen3-8B wrote (plus honest postmortem of the 1 rule it missed)</summary>

Verbatim rule bank from [`proof/ruleworld_confirm/banks.json`](proof/ruleworld_confirm/banks.json):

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

**Why it lost 4 games to the empty baseline:** Every single loss came from an over-narrow rule caused by sparse Day-0 examples. Rendered rule 6 (bank ID `R6`, engine template 3—one of the 6 hidden rule types) only had *one* training example on Day 0 (`red ceramic, section B, load 44`), so the model bundled all four attributes into the rule and missed all 8 test cases for template 3 (`0/8`). Meanwhile, engine templates 1, 2, 5, and 6 scored **8/8** and template 4 scored **7/8** (missing a single part at `load = 28` vs. its learned threshold `load > 29`).

</details>

### 2. Episodic Memory Cards Cut Reasoning Tokens by 39% (`TextWorld`)

In TextWorld treasure hunts, an **episodic card** is a short structured summary saved after the agent wins a quest and retrieved later when a similar world appears. On **50 fresh worlds** (`300` evaluation episodes across 25 world pairs × 2 repeats, [`proof/textworld_recall/main-report.json`](proof/textworld_recall/main-report.json)), relevant memory beat both the empty baseline and a matched-size foreign card while slashing reasoning compute:

| Condition (TextWorld Recall) | Win Rate | Path Efficiency (`Mean SPL`) | Mean Episode Length (all episodes) | Total Reasoning Tokens | Paired Gain vs. Relevant (95% LCB, `p`) |
|---|---:|---:|---:|---:|---|
| **Relevant memory card** | **72/100 (72%)** | **0.609** | **9.42 steps** | **612,721** | — |
| **No memory** | 47/100 (47%) | 0.332 | 12.14 steps | 1,009,804 | **`+25 pp`** (LCB `+16 pp`, `p = 0.00035`) |
| **Foreign card (placebo)** | 52/100 (52%) | 0.346 | 12.17 steps | 939,907 | **`+20 pp`** (LCB `+12 pp`, `p = 0.00090`) |

Beyond lifting win rate by `+25` percentage points, relevant memory cut total reasoning tokens by **39.3%** (`612,721` vs. `1,009,804`), reduced mean episode length (`9.42` vs. `12.14` steps across all episodes), and nearly doubled path efficiency (`Mean SPL 0.609` vs. `0.332`).

---

## What Placebo Controls Caught (5 Honest Dead Ends)

In agent research, **killing a plausible-looking illusion early** is just as valuable as a win. Five promising ideas failed when put up against matched placebos:

1. **Cooking: A General Checklist Pretending to Be Memory** ([`proof/cooking_checklist/`](proof/cooking_checklist/error_cards_report.json))
   Adding structured error cards plus a live state reminder lifted fresh-world Cooking wins from **2/20 (10.0%)** to **11/20 (55.0%, `p = 0.0059`)**. Without a placebo, that looked like a huge episodic-memory breakthrough. Then the **foreign-card placebo won 6/14 (42.9%)**, triggering a deterministic early stop (`best_p = 0.0898 > 0.05`). [A follow-up test](proof/cooking_checklist/checklist_separation_report.json) moved the shared kitchen checklist into all arms and proved the checklist alone scored **5/12 (41.7%)** vs. **4/12 (33.3%)** on the 12 paired worlds (**7/20** overall for own cards before early stop). The Cooking card branch was closed without tuning.

2. **Token-Budget "Energy" Meter: No Advantage Over Random Readings** ([`proof/energy_control/`](proof/energy_control/analysis.json))
   In our first holdout run, showing remaining token energy cut output from `957` to `690` tokens/step (`p_holm = 0.042`). When we replaced real energy numbers with shuffled random readings under the same budget rule, truthful energy showed no token-saving advantage (**732.7** vs. **678.1** tokens/turn, `p = 0.7454`). On normal non-critical turns, both spent almost the exact same amount (**742.8** vs. **746.5** tokens/turn); the shuffled arm's lower total came from hitting hard budget cutoffs more often (**8.2%** vs. **0.9%** of turns), leaving the separate effect of prompt wording vs. hard caps open.

3. **Baking Lessons Into Model Weights (`LoRA` & `OPCD`)**
   Instead of keeping rules in the prompt, we tried fine-tuning small weight adapters (`LoRA`) and online prompt-to-weight distillation (`OPCD`) on `Qwen3-8B`. Neither beat matched controls (`OPCD` difference `−0.03..+0.04`, `p ≥ 0.49`; `LoRA` **31/56** optimal episodes vs. **29/56** for both controls, `p = 0.42 / 0.39`). Decision-point snapshot tests found no consistent rule-specific signal at the turns where choices diverge, so the weight-writing branch was paused.

4. **Valence-Based Memory Selection & Detecting Stale Rules Under Drift** ([`proof/memory_drift/`](proof/memory_drift/report.json))
   - On 80 fresh TextWorld worlds, ranking memories by valence/arousal lost to random selection (**47/66 = 71.2%** vs. **50/66 = 75.8%**, `p = 0.7603`). Offline CPU diagnostics uncovered two root causes: a `0.25` similarity threshold leaked **23.75% wrong-world cards** (raising it to `0.45` dropped leaks to `0/160` while keeping `24/24` own hits), and the valence score simply tracked raw episode length/tokens (rank correlation `ρ = 0.993–1.000`).
   - Next, we asked whether recursive valence/arousal could detect **rule drift**—deciding when to stop trusting a rule bank after the world's rules silently change. Using the held-out half of our RuleWorld archive (**CPU-only, 0 GPU hours**, 48 parts × 16 orderings, 17 policies), recursive valence/arousal (`68.75%`) beat broken-link and local controls, **but lost to a dead-simple 2-step sliding window (`window:global(k=2, h=-0.4)`, `69.53%`, gap `−0.78 pp` vs. `+5 pp` target)** and caused **6.51%** harm on look-alike traps (above the `5%` cap). The hypothesis was cleanly falsified without burning a single second of GPU time.

5. **Steering & Reading the Model's Hidden Layers** ([`proof/activation_probe/`](proof/activation_probe/report.json))
   - Nudging internal activations directly (*activation steering*) hurt win rate on tuning worlds (**0.45 → 0.35**)—with an important caveat: it was only tested **without reasoning mode**, where the vector only touches short command tokens rather than a chain of thought. Re-testing steering with reasoning mode enabled remains open (blocked on adding a control-vector hook to the reasoning backend).
   - Training linear classifiers across 9 hidden layers of 4-bit Apple Silicon weights (`mlx-community/Qwen3-8B-4bit`) on **220 unique TextWorld worlds (236 attempts)** before the first move (games originally played on 4-bit quantized weights `Qwen3-8B-Q4_K_M.gguf`, activations extracted on `mlx-community/Qwen3-8B-4bit`) peaked at **`0.5768` ROC AUC** (layer 10). That edged past the model's own yes/no guess (**`0.5279`**) on paper, but the `+0.049` gap was statistically indistinguishable from noise (`95% CI [-0.0854, +0.1802]` crosses zero)—and it trailed a simple bag-of-words text classifier (**`0.6041`**, diff `−0.027`, `95% CI [-0.1382, +0.0832]`). On layer 18, the outcome direction was orthogonal to the earlier steering vector (`cosine similarity = -0.0051`).
   - **What we're testing now:** Instead of guessing difficulty *between different worlds* before the first turn, our active experiment tests whether hidden layers distinguish winning vs. losing attempts *of the exact same world* across four mid-episode checkpoints (before turn 1, right after the first action, before turn 3, and before turn 5) on a single matched backend.

<details>
<summary>Deep dive: Rule-drift policy leaderboard (CPU-only) & 9-layer hidden-state probe table</summary>

**Rule-drift memory trust — top policies on held-out half of RuleWorld (48 parts × 16 orderings, 0 GPU hours):**

*Legend: `W_C` = win rate under rule drift, `W_S` = win rate in a stable world, `W_I` = win rate under reversed drift order, `G` = gap vs. the best direct detector `D`.*

| Policy | Rule Drift (`W_C`) | Stable World (`W_S`) | Inverse (`W_I`) | Notes |
|---|---:|---:|---:|---|
| **`window:global(k=2,h=-0.4)`** | **0.69531** | 0.86849 | **0.68799** | Best direct detector (`D`); engineering baseline for coding-agent drift |
| `ewma:global(alpha=0.5,h=-0.4)` | 0.69417 | 0.86849 | 0.68567 | Exponentially weighted moving average |
| `two_ewma:global(0.125,0.75,h=-0.2)` | 0.69084 | 0.86849 | 0.67943 | Dual-rate moving average |
| **`va:global(h=0.0)`** | **0.68750** | 0.87370 | 0.67432 | Recursive valence/arousal (`G = −0.00781`, rejected on CPU) |
| `always_bank:fixed` | 0.68685 | 0.87500 | 0.68685 | Always trust memory |
| `always_no_bank:fixed` | 0.56250 | 0.56250 | 0.56250 | Never use memory |

**Pre-action linear probe across 9 layers of `Qwen3-8B-4bit` (`eval` TF-IDF baseline = `0.6041`):**

| Layer | Normalization | Regularization `C` | `dev` CV AUC | `eval` AUC (descriptive) |
|---:|---|---:|---:|---:|
| 6 | `l2` | `1.0` | 0.6410 | 0.5434 |
| **10** (selected on `dev`) | `standard` | `0.001` | **0.6484** | **0.5768** |
| 14 | `l2` | `10.0` | 0.6314 | 0.5504 |
| 18 (cosine similarity with steering = `-0.0051`) | `l2` | `10.0` | 0.5981 | 0.5630 |
| 22 | `l2` | `1.0` | 0.5297 | 0.5328 |
| 26 | `l2` | `0.1` | 0.5626 | 0.5311 |
| 30 | `center` | `10.0` | 0.6343 | 0.5120 |
| 34 | `l2` | `0.0001` | 0.5829 | 0.5452 |
| 35 | `center` | `10.0` | 0.6220 | 0.5196 |

</details>

---

## Why This Matters for Real Coding Agents

Lifegent began as a foundational experiment on internal agent state, but its failures exposed a practical engineering problem that hits real coding agents (Claude Code, Cursor, Copilot Memory, persistent repo rules) every day:

- **One-off rules break look-alike cases:** Adding a rule after a single bug (*"always edit existing migrations when the schema changes"*) silently wrecks adjacent valid tasks (`near_miss`) unless you explicitly test exclusions alongside the bug it fixed.
- **Stale rules silently destroy performance:** When an API or convention shifts, an outdated rule bank drops win rate from **90.6%** down to **29.2%** (as our foreign-rule control proved)—and a dead-simple **2-step sliding window** catches that drift better than elaborate state math.
- **Generic checklists masquerade as memory:** Without a foreign-memory placebo, teams mistake a better system prompt for genuine episodic learning.

This directly motivated our applied discovery track: a **reproducible memory-change audit for coding-agent teams**. Before merging a new rule into a repository's agent instructions, run paired before/after evaluations on executable test tasks—including look-alike cases where the rule *must not* fire—and emit a deterministic diff report with wins, regressions, token cost, and exact reproduction commands.

---

## What We Do Not Claim

- **Single model family:** All confirmed runs used local `Qwen3-8B` (`MLX 4-bit` and `GGUF Q4_K_M`; the hidden-layer probe evaluated archived `Q4_K_M` games using `MLX 4-bit` activations, which our active trajectory-probe study eliminates by running and probing on one backend). Transfer to frontier API models and multi-file codebases is not yet proven.
- **No closed full-loop claim yet:** Proving individual pieces work (episodic recall, nightly rule distillation) does not prove that a full closed affective loop beats simpler baselines.
- **No sentience or emotions:** Every state variable is a deterministic float.
- **Private main repository:** The full research repository (`1,010` commits, raw SQLite archives, local hardware configs) remains private while a sanitized open-source release is planned separately.

---

## Proof Bundle & Verification

```text
proof/
├── README.md                 # Proof bundle guide
├── SHA256SUMS                # SHA-256 manifest for all 15 sealed artifacts
├── verify.py                 # Zero-dependency Python 3.10+ offline verifier
├── ruleworld_confirm/        # 288 games (eval.jsonl), learned & foreign banks, report.json
├── textworld_recall/         # 300-episode TextWorld recall report & diagnostics
├── cooking_checklist/        # Cooking early-stop & checklist separation reports
├── energy_control/           # Shuffled-energy placebo analysis.json
├── memory_drift/             # CPU-only 17-policy drift report, frozen params, decisions
└── activation_probe/         # 236-attempt predictions.csv, report.json, secondary.json
```

Sample output of `python3 proof/verify.py` (shown with `numpy` installed for `numpy-exact` bootstrap reproduction; environments without `numpy` print `stdlib-fallback` with identical point estimates and Monte Carlo CI endpoints within `±0.015`):

```text
[PASS] SHA256SUMS: 15/15 files verified
[PASS] RuleWorld confirmation (288 games recomputed): learned 87/96 vs no_rules 59/96 (p_holm=9.708e-07) vs foreign 28/96 (p_holm=3.469e-18); near_miss 24/24
[PASS] TextWorld episodic recall (300 episodes + diagnostics): relevant 72/100 vs none 47/100 vs foreign 52/100; SPL 0.609 vs 0.332; reasoning tokens -39.3%
[PASS] Hidden-layer outcome probe (236 attempts recomputed, numpy-exact): probe AUC 0.5768 vs stock 0.5279 (95% CI [-0.0854, +0.1802]) vs TF-IDF 0.6041 (95% CI [-0.1382, +0.0832]); cos(steering L18)=-0.0051 -> no_advance
[PASS] Rule-drift memory trust (CPU-only, 0 GPU h, 16 controls): va:global W_C=0.68750 vs window:global(k=2,h=-0.4) W_C=0.69531 (G=-0.00781 < +0.05, N_loss=0.06510 > 0.05) -> cpu_failed
[PASS] Cooking checklist separation (recomputed from per-world logs): own 11/20 vs empty 2/20 (p=0.005859) vs foreign 6/14 (futility_stopped); paired 12w checklist 5/12 vs episodic 4/12 (7/20 overall) -> pilot_positive=False
[PASS] Shuffled-energy placebo control: real 732.7 vs shuffled 678.1 gen/turn (non-crit 742.8 vs 746.5, p=0.7454) -> no advantage
ALL PROOF CHECKS PASSED.
```

See [`proof/README.md`](proof/README.md) for checksum and mutation-test (`--self-test`) details.
