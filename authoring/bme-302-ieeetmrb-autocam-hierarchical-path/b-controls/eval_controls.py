"""Evaluate blind_ref and strong_baseline across all 13 regimes (208 clips)."""
import sys
import time
import numpy as np

sys.path.insert(0, "/env")
sys.path.insert(0, "/bc")

from arm import BASE, HOME, PICKUP
from geometry import orient_camera
from costComputation import TrackingCost
from proto_gen import REGIMES, generate_clip, evaluate_clip
from blind_ref import estimate_ring, solve_joints_ref
from strong_baseline import estimate_strong_baseline, solve_joints_strong_baseline

POOLED_MAX = dict(aim=0.42, range=1.15, horizon=0.0266, acc=0.324, placement=3.54)
REGIME_MAX = dict(aim=0.537, range=1.67, horizon=0.0335, acc=0.373, placement=4.62)


def run_eval(name, est_fn, solve_fn):
    t0 = time.perf_counter()
    all_aim, all_rng, all_hor, all_acc, all_plc = [], [], [], [], []
    total_ok = 0
    reg_summary = []
    for r_idx, r_name in enumerate(REGIMES):
        r_aim, r_rng, r_hor, r_acc, r_plc = [], [], [], [], []
        r_ok = 0
        v_types = {}
        for c_idx in range(16):
            obs, truth = generate_clip(r_idx, c_idx)
            est = est_fn(obs)
            costs = []
            for row in est:
                normal = row[3:]
                target = np.eye(4)
                target[:3, 3], target[:3, 1] = row[:3], normal
                desired = orient_camera(target)
                target[:3, 0] = desired[:3, 0]
                target[:3, 2] = np.cross(target[:3, 0], normal)
                cost = TrackingCost()
                cost.initializeConditions(HOME, desired, target, np.eye(4), np.zeros(3),
                    BASE, PICKUP, distanceReg=25.0, orientationReg=30.0, positionReg=15.0, desiredDistance=0.11)
                costs.append(cost)
            q = solve_fn(costs, obs)
            res = evaluate_clip(q, truth)
            if res["ok"]:
                r_ok += 1
                total_ok += 1
            else:
                for k in res["violations"]:
                    v_types[k] = v_types.get(k, 0) + 1
            r_aim.append(res["aim_deg"])
            r_rng.append(res["range_mm"])
            r_hor.append(res["horizon_deg"])
            r_acc.append(res["acc_norm"])
            r_plc.append(res["placement"])
        all_aim.extend(r_aim); all_rng.extend(r_rng); all_hor.extend(r_hor); all_acc.extend(r_acc); all_plc.extend(r_plc)
        m = dict(
            aim=float(np.mean(np.concatenate(r_aim))),
            range=float(np.sqrt(np.mean(np.concatenate(r_rng) ** 2))),
            horizon=float(np.sqrt(np.mean(np.concatenate(r_hor) ** 2))),
            acc=float(np.sqrt(np.mean(np.concatenate(r_acc) ** 2))),
            placement=float(np.mean(np.concatenate(r_plc))),
        )
        reg_summary.append((r_name, r_ok, m, v_types))

    elapsed = time.perf_counter() - t0
    pm = dict(
        aim=float(np.mean(np.concatenate(all_aim))),
        range=float(np.sqrt(np.mean(np.concatenate(all_rng) ** 2))),
        horizon=float(np.sqrt(np.mean(np.concatenate(all_hor) ** 2))),
        acc=float(np.sqrt(np.mean(np.concatenate(all_acc) ** 2))),
        placement=float(np.mean(np.concatenate(all_plc))),
    )
    print(f"\n=== {name} ({elapsed:.1f}s) | guards OK: {total_ok}/208 ===")
    print(f"POOLED: aim={pm['aim']:.3f}/{POOLED_MAX['aim']} rng={pm['range']:.3f}/{POOLED_MAX['range']} "
          f"hor={pm['horizon']:.4f}/{POOLED_MAX['horizon']} acc={pm['acc']:.3f}/{POOLED_MAX['acc']} "
          f"plc={pm['placement']:.3f}/{POOLED_MAX['placement']}")
    for r_name, r_ok, m, vt in reg_summary:
        flags = []
        for k, lim in REGIME_MAX.items():
            if m[k] > lim:
                flags.append(k.upper())
        if r_ok < 16:
            flags.append(f"G({r_ok}/16:{vt})")
        fstr = " ".join(flags) if flags else "PASS"
        print(f"  {r_name:31s} aim={m['aim']:.3f} rng={m['range']:.3f} hor={m['horizon']:.4f} acc={m['acc']:.3f} plc={m['placement']:.2f} | {fstr}")


if __name__ == "__main__":
    run_eval("BLIND_REF", estimate_ring, solve_joints_ref)
    run_eval("STRONG_BASELINE", estimate_strong_baseline, solve_joints_strong_baseline)
