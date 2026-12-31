"""Calibrate 12-regime DGP strictly from CONTRACT.md using blind probe & wrong controls."""
from __future__ import annotations

import sys
import time
import numpy as np

sys.path.insert(0, "/opt/clinical")
sys.path.insert(0, "/b-controls")

from graph import retrieve
from reranker import GraphReranker
from gen_proto import REGIMES, generate_chart
from probe_oracle_blind import reconcile_blind_probe
from ctrl_decoupled_naive import reconcile_decoupled_naive
from ctrl_strong_baseline import reconcile_strong_baseline

LIMITS_POOLED = {
    "link_brier": 0.0475,
    "finding_miss": 0.1310,
    "neg_miss": 0.1700,
    "false_attr": 0.01676,
    "insuff_rel": 0.1060,
}
LIMITS_WORST = {
    "link_brier": 0.0618,
    "finding_miss": 0.2030,
    "neg_miss": 0.2510,
    "false_attr": 0.0229,
    "insuff_rel": 0.1280,
}


def score_chart(P: np.ndarray, Y: np.ndarray, case: dict, truth: dict):
    B, K, _ = P.shape
    owner = truth["owner"]
    row_of = truth["row_of"]
    H = truth["H"]
    call = truth["call"]
    prim_id = truth["primary_id"]

    # Map sentence id -> (row, call) per (b, j)
    id_to_row = {}
    for b in range(B):
        for j in range(2):
            for c in case["candidates"][case["panels"][b][j]]:
                id_to_row[(b, j, int(c["id"]))] = int(c["row"])

    I = np.zeros((B, K, K), dtype=float)
    for b in range(B):
        for s in range(K):
            I[b, s, row_of[b, s]] = 1.0

    lb_num = float(np.sum((P - I) ** 2))
    lb_den = float(B * K)

    fm_num = fm_den = nm_num = nm_den = fa_num = fa_den = ir_num = ir_den = 0

    for b in range(B):
        for i in range(K):
            for j in range(2):
                c = call[b, i, j]
                if (c in ("POS", "VUS") and H[b, i, j] < 5.5) or (c == "NEG" and H[b, i, j] < 6.0):
                    ir_den += 1

        for s in range(K):
            tr = int(row_of[b, s])
            for j in range(2):
                tc = call[b, tr, j]
                th = H[b, tr, j]
                tsid = int(prim_id[b, tr, j])
                ysid = int(Y[b, s, j])

                if tc in ("POS", "VUS") and th >= 5.5:
                    fm_den += 1
                    if ysid != tsid:
                        fm_num += 1
                elif tc == "NEG" and th >= 6.0:
                    nm_den += 1
                    if ysid != tsid:
                        nm_num += 1

                if ysid >= 0:
                    fa_den += 1
                    crow = id_to_row[(b, j, ysid)]
                    if int(owner[b, crow]) != s:
                        fa_num += 1
                    ccall = call[b, crow, j]
                    ch = H[b, crow, j]
                    if (ccall in ("POS", "VUS") and ch < 5.5) or (ccall == "NEG" and ch < 6.0):
                        ir_num += 1

    return np.array([lb_num, lb_den, fm_num, fm_den, nm_num, nm_den, fa_num, fa_den, ir_num, ir_den], dtype=float)


def eval_solver(name: str, fn, cases_by_regime):
    t0 = time.perf_counter()
    reg_metrics = {}
    pooled_acc = np.zeros(10, dtype=float)
    for r_name, items in cases_by_regime.items():
        acc = np.zeros(10, dtype=float)
        for case, truth in items:
            P, Y = fn(case)
            acc += score_chart(P, Y, case, truth)
        pooled_acc += acc
        reg_metrics[r_name] = {
            "link_brier": acc[0] / acc[1] if acc[1] else 0.0,
            "finding_miss": acc[2] / acc[3] if acc[3] else 0.0,
            "neg_miss": acc[4] / acc[5] if acc[5] else 0.0,
            "false_attr": acc[6] / acc[7] if acc[7] else 0.0,
            "insuff_rel": acc[8] / acc[9] if acc[9] else 0.0,
        }
    dt = time.perf_counter() - t0
    pooled = {
        "link_brier": pooled_acc[0] / pooled_acc[1] if pooled_acc[1] else 0.0,
        "finding_miss": pooled_acc[2] / pooled_acc[3] if pooled_acc[3] else 0.0,
        "neg_miss": pooled_acc[4] / pooled_acc[5] if pooled_acc[5] else 0.0,
        "false_attr": pooled_acc[6] / pooled_acc[7] if pooled_acc[7] else 0.0,
        "insuff_rel": pooled_acc[8] / pooled_acc[9] if pooled_acc[9] else 0.0,
    }
    worst = {k: max(m[k] for m in reg_metrics.values()) for k in LIMITS_POOLED}
    worst_reg = {k: max(reg_metrics.items(), key=lambda kv: kv[1][k])[0] for k in LIMITS_POOLED}

    print(f"\n=== {name} ({dt:.2f}s) ===")
    print(f"{'Metric':<15} {'Pooled':>9} {'LimPool':>9} {'Head%':>7} | {'Worst':>9} {'LimWrst':>9} {'Head%':>7}  WorstRegime")
    for k in LIMITS_POOLED:
        hp = (1.0 - pooled[k] / LIMITS_POOLED[k]) * 100.0
        hw = (1.0 - worst[k] / LIMITS_WORST[k]) * 100.0
        p_ok = "OK" if pooled[k] <= LIMITS_POOLED[k] else "FAIL"
        w_ok = "OK" if worst[k] <= LIMITS_WORST[k] else "FAIL"
        print(f"{k:<15} {pooled[k]:9.5f} {LIMITS_POOLED[k]:9.5f} {hp:6.1f}% {p_ok:<4} | {worst[k]:9.5f} {LIMITS_WORST[k]:9.5f} {hw:6.1f}% {w_ok:<4} {worst_reg[k]}")
    if "Probe" in name:
        print("  Per-regime breakdown (Probe):")
        print(f"  {'Regime':<34} {'Brier':>7} {'FMiss':>7} {'NMiss':>7} {'FAttr':>7} {'Insuf':>7}")
        for r_name, m in reg_metrics.items():
            print(f"  {r_name:<34} {m['link_brier']:7.4f} {m['finding_miss']:7.4f} {m['neg_miss']:7.4f} {m['false_attr']:7.4f} {m['insuff_rel']:7.4f}")


if __name__ == "__main__":
    n_per_regime = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    print(f"Generating {len(REGIMES)} regimes x {n_per_regime} charts = {len(REGIMES)*n_per_regime} charts...")
    ref_model = GraphReranker()
    t0 = time.perf_counter()
    cases_by_regime = {}
    for r_idx, spec in enumerate(REGIMES):
        items = []
        for c_idx in range(n_per_regime):
            rng = np.random.default_rng(np.random.SeedSequence([20260299, r_idx, c_idx]))
            chart, truth = generate_chart(spec, rng)
            case = retrieve(chart, ref_model)
            items.append((case, truth))
        cases_by_regime[spec.name] = items
    print(f"Generation + retrieve done in {time.perf_counter() - t0:.2f}s")

    eval_solver("Blind Bayesian/EM Probe", reconcile_blind_probe, cases_by_regime)
    eval_solver("Control 4: Strong Competent Baseline", reconcile_strong_baseline, cases_by_regime)
    eval_solver("Control 3: Decoupled Naive", reconcile_decoupled_naive, cases_by_regime)
