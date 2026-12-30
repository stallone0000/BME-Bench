"""Run blind calibration of our 12 hidden regimes against ref_full and all wrong controls."""
import sys
import time
import numpy as np
import torch

sys.path.insert(0, "/workspace")
sys.path.insert(0, "/bcontrols")

import pipeline
import fusion
from hidden_suite import generate_all_cases, evaluate_prediction, CEILINGS, REGIME_SPECS
from solvers import make_decoder_class


def eval_solver(name: str, cases: list[dict]):
    t0 = time.perf_counter()
    decoder_cls = make_decoder_class(name)
    fusion.Decoder = decoder_cls
    pipeline.Decoder = decoder_cls

    n_reg = len(REGIME_SPECS)
    reg_metrics = {r: [] for r in range(n_reg)}
    hard_fails = 0

    for c in cases:
        # Make inputs read-only to test contract compliance
        scan_ro = {}
        for k, v in c["scan"].items():
            arr = v.copy()
            arr.setflags(write=False)
            scan_ro[k] = arr
        try:
            pred = pipeline.decode(scan_ro)
            res = evaluate_prediction(c, pred)
        except Exception as e:
            res = {"ok": False, "error": str(e), "landmark": 999.0, "ct": 999.0, "logvol": 999.0, "transition": 999.0}
        if not res["ok"]:
            hard_fails += 1
        reg_metrics[c["regime_idx"]].append(res)

    elapsed = time.perf_counter() - t0

    # Aggregate per regime and pooled
    reg_agg = {}
    for r in range(n_reg):
        reg_agg[r] = {
            m: 0.5 * (reg_metrics[r][0][m] + reg_metrics[r][1][m])
            for m in ("landmark", "ct", "logvol", "transition")
        }
    pooled = {
        m: float(np.mean([reg_agg[r][m] for r in range(n_reg)]))
        for m in ("landmark", "ct", "logvol", "transition")
    }
    worst_reg = {
        m: max(reg_agg[r][m] for r in range(n_reg))
        for m in ("landmark", "ct", "logvol", "transition")
    }
    reg_fails = {m: sum(1 for r in range(n_reg) if reg_agg[r][m] > CEILINGS["regime"][m]) for m in ("landmark", "ct", "logvol", "transition")}
    pooled_fails = {m: pooled[m] > CEILINGS["pooled"][m] for m in ("landmark", "ct", "logvol", "transition")}
    passed = (hard_fails == 0) and (sum(reg_fails.values()) == 0) and (not any(pooled_fails.values()))

    print(f"\n=== {name} | PASS={passed} | time={elapsed:.1f}s | hard_fails={hard_fails} ===")
    for m in ("landmark", "ct", "logvol", "transition"):
        pc = CEILINGS["pooled"][m]
        rc = CEILINGS["regime"][m]
        p_hd = (1.0 - pooled[m] / pc) * 100.0
        r_hd = (1.0 - worst_reg[m] / rc) * 100.0
        print(
            f"  {m:10s}: pooled={pooled[m]:.5f} (ceil {pc}, hd={p_hd:+.1f}%) | "
            f"worst_reg={worst_reg[m]:.5f} (ceil {rc}, hd={r_hd:+.1f}%, fails={reg_fails[m]}/12)"
        )
    if name == "ref_full":
        print("  Per-regime breakdown for ref_full:")
        for r in range(n_reg):
            a = reg_agg[r]
            print(
                f"    {REGIME_SPECS[r]['name']:30s} "
                f"lm={a['landmark']:.4f} ct={a['ct']:.2f} lv={a['logvol']:.5f} tr={a['transition']:.5f}"
            )


if __name__ == "__main__":
    print("Generating 24 hidden phantoms across 12 regimes...")
    t0 = time.perf_counter()
    cases = generate_all_cases()
    print(f"Generated 24 phantoms in {time.perf_counter() - t0:.2f}s")
    print("Nonlinearity RMS across regimes:", [round(cases[2*r]["nonlin_rms"], 2) for r in range(12)])

    names = sys.argv[1:] if len(sys.argv) > 1 else [
        "ref_full",
        "ctrl_naive_linear",
        "ctrl_strong_vel_nav",
        "ctrl_strong_bch1",
        "ctrl_strong_isotropic",
        "ctrl_strong_no_smooth",
        "ctrl_strong_ols_nofeather",
        "ctrl_strong_deg1_drift",
    ]
    for n in names:
        eval_solver(n, cases)
