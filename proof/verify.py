#!/usr/bin/env python3
"""Offline verifier for the Lifegent empirical report proof bundle.

Uses only the Python 3.10+ standard library by default. If ``numpy`` is
installed, the T-57 cluster bootstrap uses ``numpy.random.default_rng(57)`` to
reproduce the archived 95% confidence intervals to 1e-9; otherwise it falls
back to ``random.Random(57)`` and checks sign agreement and Monte Carlo
proximity.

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
    assert len(lines) == 15, f"expected 15 entries in SHA256SUMS, got {len(lines)}"
    for line in lines:
        expected_hash, rel_path = line.split(None, 1)
        rel_path = rel_path.lstrip("*")
        if overrides and rel_path in overrides:
            expected_hash = overrides[rel_path]
        actual_hash = sha256_file(proof_dir / rel_path)
        assert actual_hash == expected_hash, (
            f"SHA-256 mismatch for {rel_path}: expected {expected_hash}, got {actual_hash}"
        )
    return len(lines)


def verify_t139(
    proof_dir: Path,
    eval_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    tdir = proof_dir / "t139_ruleworld_confirm"
    report = json.loads((tdir / "report.json").read_text(encoding="utf-8"))
    banks = json.loads((tdir / "banks.json").read_text(encoding="utf-8"))

    assert sha256_file(tdir / "dev_bank.json") == banks["sha256"]["learned_rules"], (
        "T-139 dev_bank.json hash mismatch"
    )
    assert banks["rendered"]["no_rules"] == "", "T-139 no_rules bank must be empty"

    if eval_rows is None:
        eval_rows = [
            json.loads(line)
            for line in (tdir / "eval.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    assert len(eval_rows) == 288, f"expected 288 eval rows, got {len(eval_rows)}"
    by_arm_task: dict[str, dict[str, dict[str, Any]]] = {
        "learned_rules": {},
        "no_rules": {},
        "foreign_rules": {},
    }
    for row in eval_rows:
        arm = row["arm"]
        assert arm in by_arm_task, f"unexpected arm: {arm}"
        by_arm_task[arm][row["task_id"]] = row

    task_ids = sorted(by_arm_task["learned_rules"])
    assert len(task_ids) == 96, f"expected 96 unique task_ids, got {len(task_ids)}"
    for arm in ("no_rules", "foreign_rules"):
        assert sorted(by_arm_task[arm]) == task_ids, f"task_id mismatch for {arm}"

    # Verify per-arm totals, kind breakdowns, and template breakdowns against report.json
    for arm, rows_map in by_arm_task.items():
        rows = list(rows_map.values())
        wins_all = sum(1 for r in rows if r["success"])
        assert wins_all == report["metrics"][arm]["all"]["wins"], f"T-139 {arm} total wins mismatch"
        for kind, expected_n in (("triggered", 48), ("near_miss", 24), ("routine", 24)):
            sub = [r for r in rows if r["kind"] == kind]
            assert len(sub) == expected_n, f"T-139 {arm} {kind} count mismatch"
            wins_k = sum(1 for r in sub if r["success"])
            assert wins_k == report["metrics"][arm][kind]["wins"], (
                f"T-139 {arm} {kind} wins mismatch"
            )
        for rule_idx in range(1, 7):
            for kind, expected_n in (("triggered", 8), ("near_miss", 4)):
                sub = [r for r in rows if r["kind"] == kind and r["focus_rule"] == rule_idx]
                assert len(sub) == expected_n
                wins_r = sum(1 for r in sub if r["success"])
                assert wins_r == report["metrics"][arm]["templates"][str(rule_idx)][kind]["wins"]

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
            assert paired_stats[comp_key][field] == saved[field], (
                f"T-139 {comp_key}.{field} mismatch"
            )
        assert round(paired_stats[comp_key]["p_exact"], 6) == saved["p_exact"], (
            f"T-139 {comp_key}.p_exact mismatch"
        )
        assert round(paired_stats[comp_key]["p_holm"], 6) == saved["p_holm"], (
            f"T-139 {comp_key}.p_holm mismatch"
        )

    nm_drop = (
        report["metrics"]["no_rules"]["near_miss"]["wins"]
        - report["metrics"]["learned_rules"]["near_miss"]["wins"]
    )
    assert nm_drop == 0 and nm_drop == report["near_miss_drop_vs_no_rules"]
    assert report["verdict"] == "confirmed"
    return {
        "learned_wins": report["metrics"]["learned_rules"]["all"]["wins"],
        "no_rules_wins": report["metrics"]["no_rules"]["all"]["wins"],
        "foreign_wins": report["metrics"]["foreign_rules"]["all"]["wins"],
        "near_miss_learned": report["metrics"]["learned_rules"]["near_miss"]["wins"],
        "p_holm_no_rules": paired_stats["learned_vs_no_rules"]["p_holm"],
        "p_holm_foreign": paired_stats["learned_vs_foreign_rules"]["p_holm"],
    }


def verify_t57(
    proof_dir: Path,
    rows: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    tdir = proof_dir / "t57_activation_probe"
    report = json.loads((tdir / "report.json").read_text(encoding="utf-8"))
    pred_path = tdir / "predictions.csv"

    raw_csv = pred_path.read_bytes()
    csv_hashes = {sha256_bytes(raw_csv), sha256_bytes(raw_csv.replace(b"\n", b"\r\n"))}
    assert report["predictions_sha256"] in csv_hashes, "T-57 predictions.csv SHA mismatch"

    if rows is None:
        with pred_path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))

    assert len(rows) == 236, f"expected 236 T-57 rows, got {len(rows)}"
    dev_worlds = {r["world_group_id"] for r in rows if r["split"] == "dev"}
    eval_rows = [r for r in rows if r["split"] == "eval"]
    eval_worlds = {r["world_group_id"] for r in eval_rows}
    assert dev_worlds.isdisjoint(eval_worlds), "T-57 split leakage: dev and eval worlds overlap"
    assert len(eval_worlds) == report["n_eval_worlds"] == 110
    assert len(eval_rows) == report["n_eval_attempts_valid"] == 117

    y = [int(r["outcome"]) for r in eval_rows]
    p_stock = [float(r["pred_stock"]) for r in eval_rows]
    p_text = [float(r["pred_text"]) for r in eval_rows]
    p_probe = [float(r["pred_probe"]) for r in eval_rows]
    app_v = [float(r["appraiser_v"]) for r in eval_rows]

    auc_stock = roc_auc(y, p_stock)
    auc_text = roc_auc(y, p_text)
    auc_probe = roc_auc(y, p_probe)
    diff_stock = auc_probe - auc_stock
    diff_text = auc_probe - auc_text
    r_val = pearson_r(p_probe, app_v)
    rho_val = spearman_rho(p_probe, app_v)

    m = report["metrics"]
    assert math.isclose(auc_stock, m["auc_stock"], abs_tol=1e-12)
    assert math.isclose(auc_text, m["auc_text"], abs_tol=1e-12)
    assert math.isclose(auc_probe, m["auc_probe"], abs_tol=1e-12)
    assert math.isclose(diff_stock, m["diff_probe_minus_stock"], abs_tol=1e-12)
    assert math.isclose(diff_text, m["diff_probe_minus_text"], abs_tol=1e-12)
    assert math.isclose(r_val, report["secondary_appraiser_v"]["pearson_r"], abs_tol=1e-12)
    assert math.isclose(rho_val, report["secondary_appraiser_v"]["spearman_rho"], abs_tol=1e-12)

    # Cluster bootstrap (10,000 samples, seed=57) matching scripts/t57_valence_probe.py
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

    for got, exp in zip(ci_stock, m["ci95_probe_minus_stock"]):
        assert abs(got - exp) <= tol, f"T-57 ci_stock mismatch: {got} vs {exp}"
    for got, exp in zip(ci_text, m["ci95_probe_minus_text"]):
        assert abs(got - exp) <= tol, f"T-57 ci_text mismatch: {got} vs {exp}"
    assert ci_stock[0] < 0.0 and ci_text[0] < 0.0
    assert report["status"] == "no_advance" and report["advance_to_agent_test"] is False

    return {
        "auc_probe": auc_probe,
        "auc_stock": auc_stock,
        "auc_text": auc_text,
        "ci_stock": ci_stock,
        "ci_text": ci_text,
        "cos_t5_l18": report["secondary"]["t5_cosine_layer_18"]["cosine_dir_v"],
        "boot_mode": boot_mode,
    }


def verify_t142(proof_dir: Path) -> dict[str, Any]:
    tdir = proof_dir / "t142_memory_trust"
    report = json.loads((tdir / "report.json").read_text(encoding="utf-8"))
    cpu = report["cpu"]
    ev = cpu["eval"]

    decisions = json.loads((tdir / "decisions.json").read_text(encoding="utf-8"))
    frozen = json.loads((tdir / "frozen.json").read_text(encoding="utf-8"))
    assert decisions["full_stream_sha256"] == cpu["decisions_sha256"]
    assert frozen == cpu["frozen"]
    assert cpu["cpu_pass"] is False
    assert report["pilot"]["status"] == "not_run"
    assert report["confirm"]["status"] == "not_run"

    va_wc = ev["va_global"]["W_C"]
    ctrl_by_id = {c["policy"]["policy_id"]: c for c in ev["controls"]}
    win_d = ctrl_by_id["window:global(k=2,h=-0.4)"]
    assert ev["D"]["policy_id"] == "window:global(k=2,h=-0.4)"
    assert math.isclose(va_wc, 0.6875, abs_tol=1e-12)
    assert math.isclose(win_d["W_C"], 0.6953125, abs_tol=1e-12)
    assert math.isclose(ev["metrics"]["G"], va_wc - win_d["W_C"], abs_tol=1e-12)
    assert ev["metrics"]["G"] < 0.05
    assert math.isclose(ev["metrics"]["N_loss"], 25 / 384, abs_tol=1e-12)
    assert ev["metrics"]["N_loss"] > 0.05
    assert cpu["conditions"]["G_ge_005"] is False
    assert cpu["conditions"]["N_loss_le_005"] is False

    return {
        "va_wc": va_wc,
        "window_wc": win_d["W_C"],
        "G": ev["metrics"]["G"],
        "N_loss": ev["metrics"]["N_loss"],
        "n_controls": len(ev["controls"]),
    }


def verify_t116(proof_dir: Path) -> dict[str, Any]:
    tdir = proof_dir / "t116_textworld_recall"
    report = json.loads((tdir / "main-report.json").read_text(encoding="utf-8"))
    assert report["verdict"] == "pass" and report["complete"] is True
    assert report["rows"] == 300 and report["technical_stops"] == 0
    arms = report["arms"]
    assert arms["relevant"]["wins"] == 72 and arms["relevant"]["episodes"] == 100
    assert arms["none"]["wins"] == 47 and arms["none"]["episodes"] == 100
    assert arms["foreign_card"]["wins"] == 52 and arms["foreign_card"]["episodes"] == 100
    assert report["relevant_minus_none"]["ci95_lower_pp"] == 16.0
    assert report["relevant_minus_foreign_card"]["ci95_lower_pp"] == 12.0
    assert arms["relevant"]["think_tokens"] == 612721
    assert arms["none"]["think_tokens"] == 1009804
    return {
        "relevant": arms["relevant"]["wins"],
        "none": arms["none"]["wins"],
        "foreign": arms["foreign_card"]["wins"],
        "spl_relevant": arms["relevant"]["mean_spl"],
        "spl_none": arms["none"]["mean_spl"],
        "token_drop_pct": 100.0 * (1.0 - arms["relevant"]["think_tokens"] / arms["none"]["think_tokens"]),
    }


def verify_t130_t132(proof_dir: Path) -> dict[str, Any]:
    tdir = proof_dir / "t130_t132_cooking"
    r130 = json.loads((tdir / "t130_report.json").read_text(encoding="utf-8"))
    r132 = json.loads((tdir / "t132_report.json").read_text(encoding="utf-8"))

    assert r130["confirm_pass"] is False and r130["futility_stopped"] is True
    assert r130["totals"]["own_sr"]["won"] == 11 and r130["totals"]["own_sr"]["n_done"] == 20
    assert r130["totals"]["empty_sr"]["won"] == 2 and r130["totals"]["empty_sr"]["n_done"] == 20
    assert r130["totals"]["foreign_sr"]["won"] == 6 and r130["totals"]["foreign_sr"]["n_done"] == 14
    assert math.isclose(r130["comparisons"]["own_sr_vs_empty_sr"]["p_exact"], 0.00585938, abs_tol=1e-7)

    assert r132["pilot_positive"] is False and r132["futility_stopped"] is True
    assert r132["totals"]["own_cl_sr"]["won"] == 7 and r132["totals"]["own_cl_sr"]["n_done"] == 20
    assert r132["totals"]["empty_cl_sr"]["won"] == 5 and r132["totals"]["empty_cl_sr"]["n_done"] == 12
    return {
        "t130_own": r130["totals"]["own_sr"]["won"],
        "t130_empty": r130["totals"]["empty_sr"]["won"],
        "t130_foreign": r130["totals"]["foreign_sr"]["won"],
        "t132_empty_cl": r132["totals"]["empty_cl_sr"]["won"],
    }


def verify_t98(proof_dir: Path) -> dict[str, Any]:
    tdir = proof_dir / "t98_energy_control"
    d98 = json.loads((tdir / "analysis.json").read_text(encoding="utf-8"))
    p_val = d98["E"]["p"]
    real_gpt = d98["descriptive"]["homeostat-on-repeat"]["gen_per_turn"]
    shuf_gpt = d98["descriptive"]["homeostat-shuffled"]["gen_per_turn"]
    assert math.isclose(p_val, 0.7453627318634068, abs_tol=1e-12)
    assert real_gpt > shuf_gpt  # real energy did not save tokens over shuffled control
    return {"p": p_val, "real_gen_per_turn": real_gpt, "shuffled_gen_per_turn": shuf_gpt}


def run_all(proof_dir: Path) -> None:
    n_files = verify_checksums(proof_dir)
    r139 = verify_t139(proof_dir)
    r116 = verify_t116(proof_dir)
    r57 = verify_t57(proof_dir)
    r142 = verify_t142(proof_dir)
    r130 = verify_t130_t132(proof_dir)
    r98 = verify_t98(proof_dir)

    print(f"[PASS] SHA256SUMS: {n_files}/15 files verified")
    print(
        f"[PASS] T-139 RuleWorld confirm (288 games recomputed): "
        f"learned {r139['learned_wins']}/96 vs no_rules {r139['no_rules_wins']}/96 "
        f"(p_holm={r139['p_holm_no_rules']:.3e}) vs foreign {r139['foreign_wins']}/96 "
        f"(p_holm={r139['p_holm_foreign']:.3e}); near_miss {r139['near_miss_learned']}/24"
    )
    print(
        f"[PASS] T-116 TextWorld recall (300 episodes): "
        f"relevant {r116['relevant']}/100 vs none {r116['none']}/100 vs foreign {r116['foreign']}/100; "
        f"SPL {r116['spl_relevant']:.3f} vs {r116['spl_none']:.3f}; "
        f"reasoning tokens -{r116['token_drop_pct']:.1f}%"
    )
    print(
        f"[PASS] T-57 Activation probe (236 attempts recomputed, {r57['boot_mode']}): "
        f"probe AUC {r57['auc_probe']:.4f} vs stock {r57['auc_stock']:.4f} "
        f"(95% CI [{r57['ci_stock'][0]:+.4f}, {r57['ci_stock'][1]:+.4f}]) "
        f"vs TF-IDF {r57['auc_text']:.4f} "
        f"(95% CI [{r57['ci_text'][0]:+.4f}, {r57['ci_text'][1]:+.4f}]); "
        f"cos(T-5 L18)={r57['cos_t5_l18']:+.4f} -> no_advance"
    )
    print(
        f"[PASS] T-142 Memory trust CPU-only (0 GPU h, {r142['n_controls']} controls): "
        f"va:global W_C={r142['va_wc']:.5f} vs window:global(k=2,h=-0.4) W_C={r142['window_wc']:.5f} "
        f"(G={r142['G']:+.5f} < +0.05, N_loss={r142['N_loss']:.5f} > 0.05) -> cpu_failed"
    )
    print(
        f"[PASS] T-130/T-132 Cooking separation: "
        f"own_sr {r130['t130_own']}/20 vs empty_sr {r130['t130_empty']}/20 vs foreign_sr {r130['t130_foreign']}/14 "
        f"(futility_stopped); checklist-only {r130['t132_empty_cl']}/12 -> pilot_positive=False"
    )
    print(
        f"[PASS] T-98 Energy shuffled control: "
        f"real {r98['real_gen_per_turn']:.1f} vs shuffled {r98['shuffled_gen_per_turn']:.1f} "
        f"gen/turn (p={r98['p']:.4f}) -> no advantage"
    )
    print("ALL PROOF CHECKS PASSED.")


def run_self_test(proof_dir: Path) -> None:
    def expect_fail(label: str, expected_substr: str, fn: Any) -> None:
        try:
            fn()
        except AssertionError as exc:
            msg = str(exc)
            assert expected_substr in msg, (
                f"Self-test '{label}' failed for unexpected reason: {msg!r} (expected {expected_substr!r})"
            )
            print(f"[RED OK] {label} -> caught: {msg}")
            return
        raise RuntimeError(f"Self-test failed: mutation '{label}' was NOT caught!")

    # 1. Corrupted SHA-256 checksum
    expect_fail(
        "corrupted SHA-256 entry",
        "SHA-256 mismatch",
        lambda: verify_checksums(proof_dir, overrides={"t139_ruleworld_confirm/report.json": "0" * 64}),
    )

    # Load raw T-139 eval rows once
    t139_rows = [
        json.loads(line)
        for line in (proof_dir / "t139_ruleworld_confirm" / "eval.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]

    # 2. Swapped learned_rules and foreign_rules arms
    swapped = []
    for r in t139_rows:
        rc = dict(r)
        if rc["arm"] == "learned_rules":
            rc["arm"] = "foreign_rules"
        elif rc["arm"] == "foreign_rules":
            rc["arm"] = "learned_rules"
        swapped.append(rc)
    expect_fail(
        "swapped T-139 learned/foreign arms",
        "total wins mismatch",
        lambda: verify_t139(proof_dir, eval_rows=swapped),
    )

    # 3. Flipped single T-139 episode outcome
    flipped = [dict(r) for r in t139_rows]
    flipped[0]["success"] = not flipped[0]["success"]
    expect_fail(
        "flipped single T-139 outcome",
        "total wins mismatch",
        lambda: verify_t139(proof_dir, eval_rows=flipped),
    )

    # 4. Injected dev/eval world leakage in T-57
    with (proof_dir / "t57_activation_probe" / "predictions.csv").open("r", encoding="utf-8", newline="") as f:
        t57_rows = list(csv.DictReader(f))
    leaked = [dict(r) for r in t57_rows]
    eval_world = next(r["world_group_id"] for r in leaked if r["split"] == "eval")
    for r in leaked:
        if r["split"] == "dev":
            r["world_group_id"] = eval_world
            break
    expect_fail(
        "injected T-57 dev/eval world overlap",
        "split leakage",
        lambda: verify_t57(proof_dir, rows=leaked),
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
