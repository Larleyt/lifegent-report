#!/usr/bin/env python3
"""Offline verifier for the Lifegent empirical report proof bundle.

Uses only the Python 3.10+ standard library by default and never relies on
bare ``assert`` statements (safe under ``python3 -O``). If ``numpy`` is
installed, the hidden-layer outcome probe bootstrap uses
``numpy.random.default_rng(57)`` to reproduce the archived 95% confidence
intervals to 1e-9; otherwise it falls back to ``random.Random(57)`` and checks
sign agreement and Monte Carlo proximity.

Usage:
    python3 proof/verify.py
    python3 proof/verify.py --self-test
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

try:
    import numpy as _np
except ImportError:  # pragma: no cover - stdlib fallback path
    _np = None

PROOF_DIR = Path(__file__).resolve().parent


class VerificationError(Exception):
    """Raised whenever any proof-bundle integrity or statistical check fails."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise VerificationError(message)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def average_ranks(values: list[float]) -> list[float]:
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def roc_auc(labels: list[int], scores: list[float]) -> float:
    n_pos = sum(1 for y in labels if y == 1)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ROC AUC requires both positive and negative classes")
    ranks = average_ranks(scores)
    sum_pos_ranks = sum(r for y, r in zip(labels, ranks) if y == 1)
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def pearson_r(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return num / (dx * dy)


def spearman_rho(xs: list[float], ys: list[float]) -> float:
    return pearson_r(average_ranks(xs), average_ranks(ys))


def percentile(sorted_vals: list[float], pct: float) -> float:
    n = len(sorted_vals)
    pos = (pct / 100.0) * (n - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def one_sided_sign_test_p(n10: int, n01: int) -> float:
    n = n10 + n01
    if n == 0:
        return 1.0
    return sum(math.comb(n, k) for k in range(n10, n + 1)) / (2**n)


def holm_adjust(p_values: list[float]) -> list[float]:
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p_values[idx])
        running_max = max(running_max, val)
        adjusted[idx] = running_max
    return adjusted


def verify_checksums(proof_dir: Path, overrides: dict[str, str] | None = None) -> int:
    sums_path = proof_dir / "SHA256SUMS"
    lines = [ln.strip() for ln in sums_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    require(len(lines) == 15, f"expected 15 entries in SHA256SUMS, got {len(lines)}")
    for line in lines:
        expected_hash, rel_path = line.split(None, 1)
        rel_path = rel_path.lstrip("*")
        if overrides and rel_path in overrides:
            expected_hash = overrides[rel_path]
        actual_hash = sha256_file(proof_dir / rel_path)
        require(
            actual_hash == expected_hash,
            f"SHA-256 mismatch for {rel_path}: expected {expected_hash}, got {actual_hash}",
        )
    return len(lines)


def verify_ruleworld_confirm(
    proof_dir: Path,
    eval_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    tdir = proof_dir / "ruleworld_confirm"
    report = json.loads((tdir / "report.json").read_text(encoding="utf-8"))
    banks = json.loads((tdir / "banks.json").read_text(encoding="utf-8"))

    require(report["complete"] is True, "RuleWorld report is not complete")
    require(report["technical_errors"] == [], f"RuleWorld has technical_errors: {report['technical_errors']}")
    require(
        sha256_file(tdir / "dev_bank.json") == banks["sha256"]["learned_rules"],
        "RuleWorld dev_bank.json hash mismatch",
    )
    require(banks["rendered"]["no_rules"] == "", "RuleWorld no_rules bank must be empty")
    require(
        report["bank_audit"]["dev"]["valid"] is True
        and report["bank_audit"]["dev"]["errors"] == []
        and report["bank_audit"]["dev"]["rendered"] == banks["rendered"]["learned_rules"],
        "RuleWorld dev bank_audit mismatch",
    )
    require(
        report["bank_audit"]["foreign"]["valid"] is True
        and report["bank_audit"]["foreign"]["errors"] == []
        and report["bank_audit"]["foreign"]["rendered"] == banks["rendered"]["foreign_rules"],
        "RuleWorld foreign bank_audit mismatch",
    )

    if eval_rows is None:
        eval_rows = [
            json.loads(line)
            for line in (tdir / "eval.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    require(len(eval_rows) == 288, f"expected 288 eval rows, got {len(eval_rows)}")
    by_arm_task: dict[str, dict[str, dict[str, Any]]] = {
        "learned_rules": {},
        "no_rules": {},
        "foreign_rules": {},
    }
    for row in eval_rows:
        arm = row["arm"]
        require(arm in by_arm_task, f"unexpected arm: {arm}")
        by_arm_task[arm][row["task_id"]] = row

    task_ids = sorted(by_arm_task["learned_rules"])
    require(len(task_ids) == 96, f"expected 96 unique task_ids, got {len(task_ids)}")
    for arm in ("no_rules", "foreign_rules"):
        require(sorted(by_arm_task[arm]) == task_ids, f"task_id mismatch for {arm}")

    # Verify per-task metadata agreement across all three arms
    for tid in task_ids:
        lr = by_arm_task["learned_rules"][tid]
        for ctrl in ("no_rules", "foreign_rules"):
            cr = by_arm_task[ctrl][tid]
            require(
                cr["kind"] == lr["kind"] and cr["focus_rule"] == lr["focus_rule"],
                f"RuleWorld metadata mismatch on {tid} between learned_rules and {ctrl}",
            )

    # Verify per-arm totals, kind breakdowns, and template breakdowns against report.json
    for arm, rows_map in by_arm_task.items():
        rows = list(rows_map.values())
        wins_all = sum(1 for r in rows if r["success"])
        require(wins_all == report["metrics"][arm]["all"]["wins"], f"RuleWorld {arm} total wins mismatch")
        for kind, expected_n in (("triggered", 48), ("near_miss", 24), ("routine", 24)):
            sub = [r for r in rows if r["kind"] == kind]
            require(len(sub) == expected_n, f"RuleWorld {arm} {kind} count mismatch")
            wins_k = sum(1 for r in sub if r["success"])
            require(
                wins_k == report["metrics"][arm][kind]["wins"],
                f"RuleWorld {arm} {kind} wins mismatch",
            )
        for rule_idx in range(1, 7):
            for kind, expected_n in (("triggered", 8), ("near_miss", 4)):
                sub = [r for r in rows if r["kind"] == kind and r["focus_rule"] == rule_idx]
                require(len(sub) == expected_n, f"RuleWorld {arm} template {rule_idx} {kind} count mismatch")
                wins_r = sum(1 for r in sub if r["success"])
                require(
                    wins_r == report["metrics"][arm]["templates"][str(rule_idx)][kind]["wins"],
                    f"RuleWorld {arm} template {rule_idx} {kind} wins mismatch",
                )

    # Verify paired comparisons and exact binomial + Holm p-values
    paired_stats: dict[str, dict[str, Any]] = {}
    raw_p: list[float] = []
    comp_keys = [("learned_vs_no_rules", "no_rules"), ("learned_vs_foreign_rules", "foreign_rules")]
    for comp_key, ctrl_arm in comp_keys:
        n10 = n01 = n11 = n00 = 0
        for tid in task_ids:
            a = bool(by_arm_task["learned_rules"][tid]["success"])
            b = bool(by_arm_task[ctrl_arm][tid]["success"])
            if a and not b:
                n10 += 1
            elif not a and b:
                n01 += 1
            elif a and b:
                n11 += 1
            else:
                n00 += 1
        p_ex = one_sided_sign_test_p(n10, n01)
        raw_p.append(p_ex)
        paired_stats[comp_key] = {
            "n10": n10,
            "n01": n01,
            "n11": n11,
            "n00": n00,
            "net_wins": n10 - n01,
            "p_exact": p_ex,
        }

    holm_p = holm_adjust(raw_p)
    for (comp_key, _), p_h in zip(comp_keys, holm_p):
        paired_stats[comp_key]["p_holm"] = p_h
        saved = report["paired"][comp_key]
        for field in ("n10", "n01", "n11", "n00", "net_wins"):
            require(
                paired_stats[comp_key][field] == saved[field],
                f"RuleWorld paired {comp_key}.{field} mismatch: "
                f"got {paired_stats[comp_key][field]}, saved {saved[field]}",
            )
        require(
            round(paired_stats[comp_key]["p_exact"], 6) == saved["p_exact"],
            f"RuleWorld paired {comp_key}.p_exact mismatch",
        )
        require(
            round(paired_stats[comp_key]["p_holm"], 6) == saved["p_holm"],
            f"RuleWorld paired {comp_key}.p_holm mismatch",
        )
        require(p_h < 0.05, f"RuleWorld paired {comp_key}.p_holm not < 0.05: {p_h}")

    nm_drop = (
        report["metrics"]["no_rules"]["near_miss"]["wins"]
        - report["metrics"]["learned_rules"]["near_miss"]["wins"]
    )
    require(
        nm_drop == 0 and nm_drop == report["near_miss_drop_vs_no_rules"],
        f"RuleWorld near_miss drop mismatch: {nm_drop}",
    )
    require(report["verdict"] == "confirmed", f"RuleWorld unexpected verdict: {report['verdict']}")
    return {
        "task_ids": set(task_ids),
        "learned_wins": report["metrics"]["learned_rules"]["all"]["wins"],
        "no_rules_wins": report["metrics"]["no_rules"]["all"]["wins"],
        "foreign_wins": report["metrics"]["foreign_rules"]["all"]["wins"],
        "near_miss_learned": report["metrics"]["learned_rules"]["near_miss"]["wins"],
        "p_holm_no_rules": paired_stats["learned_vs_no_rules"]["p_holm"],
        "p_holm_foreign": paired_stats["learned_vs_foreign_rules"]["p_holm"],
    }


def verify_activation_probe(
    proof_dir: Path,
    rows: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    tdir = proof_dir / "activation_probe"
    report = json.loads((tdir / "report.json").read_text(encoding="utf-8"))
    secondary = json.loads((tdir / "secondary.json").read_text(encoding="utf-8"))
    pred_path = tdir / "predictions.csv"

    require(secondary == report["secondary"], "Activation probe secondary.json does not match report['secondary']")

    raw_csv = pred_path.read_bytes()
    crlf_csv = raw_csv.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    csv_hashes = {sha256_bytes(raw_csv), sha256_bytes(crlf_csv)}
    require(report["predictions_sha256"] in csv_hashes, "Activation probe predictions.csv SHA mismatch")

    if rows is None:
        with pred_path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))

    require(len(rows) == 236, f"expected 236 activation probe rows, got {len(rows)}")
    for idx, r in enumerate(rows):
        require(r["split"] in {"dev", "eval"}, f"Activation probe invalid split at row {idx}: {r['split']}")
        oc = int(r["outcome"])
        require(oc in (0, 1), f"Activation probe invalid outcome at row {idx}: {oc}")
        for col in ("pred_stock", "pred_text", "pred_probe", "appraiser_v"):
            val = float(r[col])
            require(math.isfinite(val), f"Activation probe non-finite {col} at row {idx}: {val}")

    dev_rows = [r for r in rows if r["split"] == "dev"]
    eval_rows = [r for r in rows if r["split"] == "eval"]

    dev_groups = {r["world_group_id"] for r in dev_rows}
    eval_groups = {r["world_group_id"] for r in eval_rows}
    dev_world_ids = {r["world_id"] for r in dev_rows}
    eval_world_ids = {r["world_id"] for r in eval_rows}
    dev_inputs = {r["input_sha256"] for r in dev_rows}
    eval_inputs = {r["input_sha256"] for r in eval_rows}

    require(dev_groups.isdisjoint(eval_groups), "Activation probe split leakage: dev and eval world_group_id overlap")
    require(dev_world_ids.isdisjoint(eval_world_ids), "Activation probe split leakage: dev and eval world_id overlap")
    require(dev_inputs.isdisjoint(eval_inputs), "Activation probe split leakage: dev and eval input_sha256 overlap")
    require(len(dev_groups) == 110, f"Activation probe expected 110 dev worlds, got {len(dev_groups)}")
    require(len(eval_groups) == report["n_eval_worlds"] == 110, "Activation probe eval world count mismatch")
    require(len(eval_rows) == report["n_eval_attempts_valid"] == 117, "Activation probe eval attempt count mismatch")

    y = [int(r["outcome"]) for r in eval_rows]
    p_stock = [float(r["pred_stock"]) for r in eval_rows]
    p_text = [float(r["pred_text"]) for r in eval_rows]
    p_probe = [float(r["pred_probe"]) for r in eval_rows]
    app_v = [float(r["appraiser_v"]) for r in eval_rows]

    win_rate = sum(y) / len(y)
    yes_rate = sum(1 for v in p_stock if v == 1.0) / len(p_stock)
    require(math.isclose(win_rate, report["win_rate"], abs_tol=1e-12), "Activation probe win_rate mismatch")
    require(math.isclose(yes_rate, report["yes_rate"], abs_tol=1e-12), "Activation probe yes_rate mismatch")

    auc_stock = roc_auc(y, p_stock)
    auc_text = roc_auc(y, p_text)
    auc_probe = roc_auc(y, p_probe)
    diff_stock = auc_probe - auc_stock
    diff_text = auc_probe - auc_text
    r_val = pearson_r(p_probe, app_v)
    rho_val = spearman_rho(p_probe, app_v)

    m = report["metrics"]
    require(math.isclose(auc_stock, m["auc_stock"], abs_tol=1e-12), "Activation probe auc_stock mismatch")
    require(math.isclose(auc_text, m["auc_text"], abs_tol=1e-12), "Activation probe auc_text mismatch")
    require(
        math.isclose(auc_probe, m["auc_probe"], abs_tol=1e-12),
        f"Activation probe auc_probe mismatch: got {auc_probe:.6f}, expected {m['auc_probe']:.6f}",
    )
    require(math.isclose(diff_stock, m["diff_probe_minus_stock"], abs_tol=1e-12), "Activation probe diff_stock mismatch")
    require(math.isclose(diff_text, m["diff_probe_minus_text"], abs_tol=1e-12), "Activation probe diff_text mismatch")
    require(
        math.isclose(r_val, report["secondary_appraiser_v"]["pearson_r"], abs_tol=1e-12),
        "Activation probe pearson_r mismatch",
    )
    require(
        math.isclose(rho_val, report["secondary_appraiser_v"]["spearman_rho"], abs_tol=1e-12),
        "Activation probe spearman_rho mismatch",
    )

    # Cluster bootstrap (10,000 samples, seed=57) over unique eval worlds
    by_world: dict[str, list[int]] = {}
    for idx, r in enumerate(eval_rows):
        by_world.setdefault(r["world_group_id"], []).append(idx)
    world_clusters = [by_world[w] for w in sorted(by_world)]
    n_worlds = len(world_clusters)
    n_boot = report["bootstrap"]["n_samples"]
    seed = report["bootstrap"]["seed"]

    diffs_stock: list[float] = []
    diffs_text: list[float] = []
    if _np is not None:
        rng = _np.random.default_rng(seed)
        for _ in range(n_boot):
            chosen = rng.integers(0, n_worlds, size=n_worlds)
            idxs = [i for c in chosen for i in world_clusters[int(c)]]
            yb = [y[i] for i in idxs]
            n_pos = sum(yb)
            if n_pos == 0 or n_pos == len(yb):
                continue
            ap = roc_auc(yb, [p_probe[i] for i in idxs])
            diffs_stock.append(ap - roc_auc(yb, [p_stock[i] for i in idxs]))
            diffs_text.append(ap - roc_auc(yb, [p_text[i] for i in idxs]))
        ci_stock = [float(_np.percentile(diffs_stock, 2.5)), float(_np.percentile(diffs_stock, 97.5))]
        ci_text = [float(_np.percentile(diffs_text, 2.5)), float(_np.percentile(diffs_text, 97.5))]
        tol = 1e-9
        boot_mode = "numpy-exact"
    else:
        rng_py = random.Random(seed)
        for _ in range(n_boot):
            chosen = [rng_py.randrange(n_worlds) for _ in range(n_worlds)]
            idxs = [i for c in chosen for i in world_clusters[c]]
            yb = [y[i] for i in idxs]
            n_pos = sum(yb)
            if n_pos == 0 or n_pos == len(yb):
                continue
            ap = roc_auc(yb, [p_probe[i] for i in idxs])
            diffs_stock.append(ap - roc_auc(yb, [p_stock[i] for i in idxs]))
            diffs_text.append(ap - roc_auc(yb, [p_text[i] for i in idxs]))
        diffs_stock.sort()
        diffs_text.sort()
        ci_stock = [percentile(diffs_stock, 2.5), percentile(diffs_stock, 97.5)]
        ci_text = [percentile(diffs_text, 2.5), percentile(diffs_text, 97.5)]
        tol = 0.015
        boot_mode = "stdlib-fallback"

    valid_fraction = len(diffs_stock) / n_boot
    require(valid_fraction >= 0.95, f"Activation probe bootstrap valid_fraction < 0.95: {valid_fraction}")
    for got, exp in zip(ci_stock, m["ci95_probe_minus_stock"]):
        require(abs(got - exp) <= tol, f"Activation probe ci_stock mismatch: {got} vs {exp}")
    for got, exp in zip(ci_text, m["ci95_probe_minus_text"]):
        require(abs(got - exp) <= tol, f"Activation probe ci_text mismatch: {got} vs {exp}")
    require(ci_stock[0] < 0.0 and ci_text[0] < 0.0, "Activation probe expected negative lower CI bounds")
    require(
        report["status"] == "no_advance" and report["advance_to_agent_test"] is False,
        "Activation probe unexpected status/advance flag",
    )

    return {
        "auc_probe": auc_probe,
        "auc_stock": auc_stock,
        "auc_text": auc_text,
        "ci_stock": ci_stock,
        "ci_text": ci_text,
        "cos_steering_l18": report["secondary"]["t5_cosine_layer_18"]["cosine_dir_v"],
        "boot_mode": boot_mode,
    }


def verify_memory_drift(proof_dir: Path, ruleworld_task_ids: set[str]) -> dict[str, Any]:
    tdir = proof_dir / "memory_drift"
    report = json.loads((tdir / "report.json").read_text(encoding="utf-8"))
    cpu = report["cpu"]
    ev = cpu["eval"]

    decisions = json.loads((tdir / "decisions.json").read_text(encoding="utf-8"))
    frozen = json.loads((tdir / "frozen.json").read_text(encoding="utf-8"))
    require(decisions["full_stream_sha256"] == cpu["decisions_sha256"], "Memory drift decisions_sha256 mismatch")
    require(frozen == cpu["frozen"], "Memory drift frozen.json mismatch")
    require(decisions["policy"] == ev["va_global"]["policy"], "Memory drift decisions policy mismatch")

    perms = decisions["perm_task_ids"]
    require(len(perms) == 16, f"Memory drift expected 16 permutations, got {len(perms)}")
    for i, perm in enumerate(perms):
        perm_set = set(perm)
        require(len(perm) == 48 and len(perm_set) == 48, f"Memory drift perm {i} must have 48 unique tasks")
        require(perm_set.issubset(ruleworld_task_ids), f"Memory drift perm {i} contains task outside RuleWorld eval set")

    require(cpu["cpu_pass"] is False, "Memory drift expected cpu_pass=False")
    require(report["pilot"]["status"] == "not_run", "Memory drift expected pilot not_run")
    require(report["confirm"]["status"] == "not_run", "Memory drift expected confirm not_run")

    va_wc = ev["va_global"]["W_C"]
    ctrl_by_id = {c["policy"]["policy_id"]: c for c in ev["controls"]}
    win_d = ctrl_by_id["window:global(k=2,h=-0.4)"]
    require(ev["D"]["policy_id"] == "window:global(k=2,h=-0.4)", "Memory drift unexpected D policy")
    require(math.isclose(va_wc, 0.6875, abs_tol=1e-12), "Memory drift va_global W_C mismatch")
    require(math.isclose(win_d["W_C"], 0.6953125, abs_tol=1e-12), "Memory drift window D W_C mismatch")
    require(math.isclose(ev["metrics"]["G"], va_wc - win_d["W_C"], abs_tol=1e-12), "Memory drift G mismatch")
    require(ev["metrics"]["G"] < 0.05, "Memory drift expected G < 0.05")
    require(math.isclose(ev["metrics"]["N_loss"], 25 / 384, abs_tol=1e-12), "Memory drift N_loss mismatch")
    require(ev["metrics"]["N_loss"] > 0.05, "Memory drift expected N_loss > 0.05")
    require(cpu["conditions"]["G_ge_005"] is False, "Memory drift expected G_ge_005=False")
    require(cpu["conditions"]["N_loss_le_005"] is False, "Memory drift expected N_loss_le_005=False")

    return {
        "va_wc": va_wc,
        "window_wc": win_d["W_C"],
        "G": ev["metrics"]["G"],
        "N_loss": ev["metrics"]["N_loss"],
        "n_controls": len(ev["controls"]),
    }


def verify_textworld_recall(proof_dir: Path) -> dict[str, Any]:
    tdir = proof_dir / "textworld_recall"
    report_path = tdir / "main-report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    diag = json.loads((tdir / "main-diagnostics.json").read_text(encoding="utf-8"))

    require(
        diag["run_report_sha256"] == sha256_file(report_path),
        "TextWorld recall main-diagnostics run_report_sha256 does not match main-report.json",
    )
    require(report["verdict"] == "pass" and report["complete"] is True, "TextWorld recall verdict/complete mismatch")
    require(report["rows"] == 300 and report["technical_stops"] == 0, "TextWorld recall rows/stops mismatch")
    arms = report["arms"]
    require(arms["relevant"]["wins"] == 72 and arms["relevant"]["episodes"] == 100, "TextWorld recall relevant mismatch")
    require(arms["none"]["wins"] == 47 and arms["none"]["episodes"] == 100, "TextWorld recall none mismatch")
    require(arms["foreign_card"]["wins"] == 52 and arms["foreign_card"]["episodes"] == 100, "TextWorld recall foreign mismatch")
    require(report["relevant_minus_none"]["ci95_lower_pp"] == 16.0, "TextWorld recall LCB vs none mismatch")
    require(report["relevant_minus_foreign_card"]["ci95_lower_pp"] == 12.0, "TextWorld recall LCB vs foreign mismatch")
    require(arms["relevant"]["think_tokens"] == 612721, "TextWorld recall relevant think_tokens mismatch")
    require(arms["none"]["think_tokens"] == 1009804, "TextWorld recall none think_tokens mismatch")

    # Cross-check main-diagnostics.json breakdowns sum exactly to main-report.json
    buckets = diag["descriptive_posthoc_by_fixed_retrieval"]
    total_worlds = sum(b["worlds"] for b in buckets.values())
    require(total_worlds == report["recall"]["worlds"] == 50, "TextWorld recall diagnostics world sum mismatch")
    for arm in ("relevant", "none", "foreign_card"):
        ep_sum = sum(b["arms"][arm]["episodes"] for b in buckets.values())
        win_sum = sum(b["arms"][arm]["wins"] for b in buckets.values())
        tok_sum = sum(b["arms"][arm]["think_tokens"] for b in buckets.values())
        require(ep_sum == arms[arm]["episodes"], f"TextWorld recall diagnostics {arm} episode sum mismatch")
        require(win_sum == arms[arm]["wins"], f"TextWorld recall diagnostics {arm} win sum mismatch")
        require(tok_sum == arms[arm]["think_tokens"], f"TextWorld recall diagnostics {arm} token sum mismatch")

    return {
        "relevant": arms["relevant"]["wins"],
        "none": arms["none"]["wins"],
        "foreign": arms["foreign_card"]["wins"],
        "spl_relevant": arms["relevant"]["mean_spl"],
        "spl_none": arms["none"]["mean_spl"],
        "token_drop_pct": 100.0 * (1.0 - arms["relevant"]["think_tokens"] / arms["none"]["think_tokens"]),
    }


def verify_cooking_checklist(proof_dir: Path) -> dict[str, Any]:
    tdir = proof_dir / "cooking_checklist"
    r_err = json.loads((tdir / "error_cards_report.json").read_text(encoding="utf-8"))
    r_sep = json.loads((tdir / "checklist_separation_report.json").read_text(encoding="utf-8"))

    # Recompute error-card confirmation totals and paired sign test from per_world_losses
    pw_err = r_err["per_world_losses"]
    require(len(pw_err) == 20, f"Cooking error-cards expected 20 per_world_losses, got {len(pw_err)}")
    for arm in ("own_sr", "empty_sr", "foreign_sr"):
        done = [w["arms"][arm] for w in pw_err if arm in w["arms"]]
        wins = sum(int(entry["won"]) for entry in done)
        require(len(done) == r_err["totals"][arm]["n_done"], f"Cooking error-cards {arm} n_done mismatch")
        require(wins == r_err["totals"][arm]["won"], f"Cooking error-cards {arm} won mismatch")

    n10 = n01 = n11 = n00 = 0
    for w in pw_err:
        a = bool(w["arms"]["own_sr"]["won"])
        b = bool(w["arms"]["empty_sr"]["won"])
        if a and not b:
            n10 += 1
        elif not a and b:
            n01 += 1
        elif a and b:
            n11 += 1
        else:
            n00 += 1
    p_err = one_sided_sign_test_p(n10, n01)
    comp_err = r_err["comparisons"]["own_sr_vs_empty_sr"]
    require((n10, n01, n11, n00) == (10, 1, 1, 8), f"Cooking error-cards paired counts mismatch: {(n10, n01, n11, n00)}")
    require(
        (comp_err["n10"], comp_err["n01"], comp_err["n11"], comp_err["n00"]) == (n10, n01, n11, n00),
        "Cooking error-cards saved paired counts mismatch",
    )
    require(math.isclose(round(p_err, 8), comp_err["p_exact"], abs_tol=1e-8), "Cooking error-cards p_exact mismatch")
    require(r_err["confirm_pass"] is False and r_err["futility_stopped"] is True, "Cooking error-cards status mismatch")

    # Recompute checklist-separation totals and 12-world paired outcomes from per_world_losses
    pw_sep = r_sep["per_world_losses"]
    require(len(pw_sep) == 20, f"Cooking separation expected 20 per_world_losses, got {len(pw_sep)}")
    for arm in ("own_cl_sr", "empty_cl_sr", "foreign_cl_sr"):
        done = [w["arms"][arm] for w in pw_sep if arm in w["arms"]]
        wins = sum(int(entry["won"]) for entry in done)
        require(len(done) == r_sep["totals"][arm]["n_done"], f"Cooking separation {arm} n_done mismatch")
        require(wins == r_sep["totals"][arm]["won"], f"Cooking separation {arm} won mismatch")

    paired_sep = [w for w in pw_sep if "own_cl_sr" in w["arms"] and "empty_cl_sr" in w["arms"]]
    require(len(paired_sep) == 12, f"Cooking separation expected 12 paired worlds, got {len(paired_sep)}")
    own_paired_wins = sum(int(w["arms"]["own_cl_sr"]["won"]) for w in paired_sep)
    empty_paired_wins = sum(int(w["arms"]["empty_cl_sr"]["won"]) for w in paired_sep)
    require(own_paired_wins == 4 and empty_paired_wins == 5, "Cooking separation paired 12-world wins mismatch")
    require(r_sep["pilot_positive"] is False and r_sep["futility_stopped"] is True, "Cooking separation status mismatch")

    return {
        "err_own": r_err["totals"]["own_sr"]["won"],
        "err_empty": r_err["totals"]["empty_sr"]["won"],
        "err_foreign": r_err["totals"]["foreign_sr"]["won"],
        "err_p": p_err,
        "sep_own_all": r_sep["totals"]["own_cl_sr"]["won"],
        "sep_own_paired": own_paired_wins,
        "sep_empty_paired": empty_paired_wins,
    }


def verify_energy_control(proof_dir: Path) -> dict[str, Any]:
    tdir = proof_dir / "energy_control"
    d_en = json.loads((tdir / "analysis.json").read_text(encoding="utf-8"))
    p_val = d_en["E"]["p"]
    real = d_en["descriptive"]["homeostat-on-repeat"]
    shuf = d_en["descriptive"]["homeostat-shuffled"]
    require(math.isclose(p_val, 0.7453627318634068, abs_tol=1e-12), "Energy control p-value mismatch")
    require(real["gen_per_turn"] > shuf["gen_per_turn"], "Energy control expected real gen_per_turn > shuffled")
    return {
        "p": p_val,
        "real_gen_per_turn": real["gen_per_turn"],
        "shuffled_gen_per_turn": shuf["gen_per_turn"],
        "real_noncrit": real["mean_tokens_per_step_noncrit"],
        "shuf_noncrit": shuf["mean_tokens_per_step_noncrit"],
    }


def run_all(proof_dir: Path) -> None:
    n_files = verify_checksums(proof_dir)
    r_rw = verify_ruleworld_confirm(proof_dir)
    r_tw = verify_textworld_recall(proof_dir)
    r_pr = verify_activation_probe(proof_dir)
    r_dr = verify_memory_drift(proof_dir, r_rw["task_ids"])
    r_ck = verify_cooking_checklist(proof_dir)
    r_en = verify_energy_control(proof_dir)

    print(f"[PASS] SHA256SUMS: {n_files}/15 files verified")
    print(
        f"[PASS] RuleWorld confirmation (288 games recomputed): "
        f"learned {r_rw['learned_wins']}/96 vs no_rules {r_rw['no_rules_wins']}/96 "
        f"(p_holm={r_rw['p_holm_no_rules']:.3e}) vs foreign {r_rw['foreign_wins']}/96 "
        f"(p_holm={r_rw['p_holm_foreign']:.3e}); near_miss {r_rw['near_miss_learned']}/24"
    )
    print(
        f"[PASS] TextWorld episodic recall (300 episodes + diagnostics): "
        f"relevant {r_tw['relevant']}/100 vs none {r_tw['none']}/100 vs foreign {r_tw['foreign']}/100; "
        f"SPL {r_tw['spl_relevant']:.3f} vs {r_tw['spl_none']:.3f}; "
        f"reasoning tokens -{r_tw['token_drop_pct']:.1f}%"
    )
    print(
        f"[PASS] Hidden-layer outcome probe (236 attempts recomputed, {r_pr['boot_mode']}): "
        f"probe AUC {r_pr['auc_probe']:.4f} vs stock {r_pr['auc_stock']:.4f} "
        f"(95% CI [{r_pr['ci_stock'][0]:+.4f}, {r_pr['ci_stock'][1]:+.4f}]) "
        f"vs TF-IDF {r_pr['auc_text']:.4f} "
        f"(95% CI [{r_pr['ci_text'][0]:+.4f}, {r_pr['ci_text'][1]:+.4f}]); "
        f"cos(steering L18)={r_pr['cos_steering_l18']:+.4f} -> no_advance"
    )
    print(
        f"[PASS] Rule-drift memory trust (CPU-only, 0 GPU h, {r_dr['n_controls']} controls): "
        f"va:global W_C={r_dr['va_wc']:.5f} vs window:global(k=2,h=-0.4) W_C={r_dr['window_wc']:.5f} "
        f"(G={r_dr['G']:+.5f} < +0.05, N_loss={r_dr['N_loss']:.5f} > 0.05) -> cpu_failed"
    )
    print(
        f"[PASS] Cooking checklist separation (recomputed from per-world logs): "
        f"own {r_ck['err_own']}/20 vs empty {r_ck['err_empty']}/20 (p={r_ck['err_p']:.6f}) "
        f"vs foreign {r_ck['err_foreign']}/14 (futility_stopped); "
        f"paired 12w checklist {r_ck['sep_empty_paired']}/12 vs episodic {r_ck['sep_own_paired']}/12 "
        f"({r_ck['sep_own_all']}/20 overall) -> pilot_positive=False"
    )
    print(
        f"[PASS] Shuffled-energy placebo control: "
        f"real {r_en['real_gen_per_turn']:.1f} vs shuffled {r_en['shuffled_gen_per_turn']:.1f} gen/turn "
        f"(non-crit {r_en['real_noncrit']:.1f} vs {r_en['shuf_noncrit']:.1f}, p={r_en['p']:.4f}) -> no advantage"
    )
    print("ALL PROOF CHECKS PASSED.")


def run_self_test(proof_dir: Path) -> None:
    def expect_fail(label: str, expected_substr: str, fn: Any) -> None:
        try:
            fn()
        except VerificationError as exc:
            msg = str(exc)
            require(
                expected_substr in msg,
                f"Self-test '{label}' failed for unexpected reason: {msg!r} (expected {expected_substr!r})",
            )
            print(f"[RED OK] {label} -> caught: {msg}")
            return
        raise VerificationError(f"Self-test failed: mutation '{label}' was NOT caught!")

    # 1. Corrupted SHA-256 checksum
    expect_fail(
        "corrupted SHA-256 entry",
        "SHA-256 mismatch",
        lambda: verify_checksums(proof_dir, overrides={"ruleworld_confirm/report.json": "0" * 64}),
    )

    rw_rows = [
        json.loads(line)
        for line in (proof_dir / "ruleworld_confirm" / "eval.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]

    # 2. Flipped single RuleWorld episode outcome (catches aggregate win count check)
    flipped = [dict(r) for r in rw_rows]
    flipped[0]["success"] = not flipped[0]["success"]
    expect_fail(
        "flipped single RuleWorld outcome",
        "total wins mismatch",
        lambda: verify_ruleworld_confirm(proof_dir, eval_rows=flipped),
    )

    # 3. Within-arm RuleWorld permutation preserving ALL arm/kind/template win totals
    #    (swap learned_rules success on template-4 triggered 15003 vs 15021)
    permuted = [dict(r) for r in rw_rows]
    for r in permuted:
        if r["arm"] == "learned_rules" and r["task_id"] == "rw-13901-15003-triggered":
            r["success"] = False
        elif r["arm"] == "learned_rules" and r["task_id"] == "rw-13901-15021-triggered":
            r["success"] = True
    expect_fail(
        "within-arm RuleWorld permutation (preserves totals, alters paired n10/n01)",
        "paired learned_vs_no_rules.n10 mismatch",
        lambda: verify_ruleworld_confirm(proof_dir, eval_rows=permuted),
    )

    with (proof_dir / "activation_probe" / "predictions.csv").open("r", encoding="utf-8", newline="") as f:
        probe_rows = list(csv.DictReader(f))

    # 4. Injected dev/eval world leakage in activation probe
    leaked = [dict(r) for r in probe_rows]
    eval_world = next(r["world_group_id"] for r in leaked if r["split"] == "eval")
    for r in leaked:
        if r["split"] == "dev":
            r["world_group_id"] = eval_world
            break
    expect_fail(
        "injected activation-probe dev/eval world overlap",
        "split leakage",
        lambda: verify_activation_probe(proof_dir, rows=leaked),
    )

    # 5. Inverted activation-probe eval pred_probe scores (catches ROC AUC check)
    inverted = [dict(r) for r in probe_rows]
    for r in inverted:
        if r["split"] == "eval":
            r["pred_probe"] = str(-float(r["pred_probe"]))
    expect_fail(
        "inverted activation-probe eval pred_probe scores",
        "auc_probe mismatch",
        lambda: verify_activation_probe(proof_dir, rows=inverted),
    )

    print("[GREEN] Running full verification on intact bundle...")
    run_all(proof_dir)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Lifegent empirical report proof bundle.")
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run in-memory RED/GREEN mutation checks before verifying the intact bundle.",
    )
    args = parser.parse_args()
    if args.self_test:
        run_self_test(PROOF_DIR)
    else:
        run_all(PROOF_DIR)
    return 0


if __name__ == "__main__":
    sys.exit(main())
