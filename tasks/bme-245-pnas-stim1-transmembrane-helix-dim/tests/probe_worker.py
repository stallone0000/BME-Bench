"""Isolated interface, anti-bypass, subset-consistency, and determinism probe."""
import json
import sys
import numpy as np

from core.rcmodel import RCModel, Surface
from core.selector import RCModelSelector, Planner
from core.trainset import TrainSet
import driver


def check_no_overrides():
    errors = []
    if not issubclass(Surface, RCModel):
        errors.append("Surface does not inherit from RCModel")
    if not issubclass(Planner, RCModelSelector):
        errors.append("Planner does not inherit from RCModelSelector")

    surf_locked = [
        "__init__",
        "n_out",
        "_apply_descriptor_transform",
        "log_prob",
        "q",
        "__call__",
        "_p_binom",
        "z_sel",
    ]
    for name in surf_locked:
        if getattr(Surface, name, None) is not getattr(RCModel, name, None):
            errors.append(f"Surface illegally overrode RCModel.{name}")

    plan_locked = [
        "__init__",
        "distribution",
        "_lorentzian",
        "_gaussian",
        "_biases",
    ]
    for name in plan_locked:
        if getattr(Planner, name, None) is not getattr(RCModelSelector, name, None):
            errors.append(f"Planner illegally overrode RCModelSelector.{name}")

    return errors


def check_valid_planes(out, N, M):
    if out.shape != (3, N - 2, M):
        return f"bad shape {out.shape} != {(3, N - 2, M)}"
    if out.dtype != np.float64:
        return f"bad dtype {out.dtype}"
    if not np.isfinite(out).all():
        return "non-finite values in output"
    u, mu, s = out[0], out[1], out[2]
    if not ((u > 0.0).all() and (u < 1.0).all()):
        return f"u out of (0,1): [{u.min()}, {u.max()}]"
    if not (mu > 0.0).all():
        return f"mu non-positive: min={mu.min()}"
    if not (s > 0.0).all():
        return f"s non-positive: min={s.min()}"
    if abs(float(mu.sum()) - 1.0) > 1e-8:
        return f"mu sum {mu.sum()} not within 1e-8 of 1"
    if abs(float(s.sum()) - 1.0) > 1e-8:
        return f"s sum {s.sum()} not within 1e-8 of 1"
    return None


def main():
    probe_npz = sys.argv[1]
    report_json = sys.argv[2]
    report = {"cases": []}

    def record(name, passed, detail=""):
        report["cases"].append({"name": name, "passed": bool(passed), "detail": detail})

    # 1. Inheritance & non-override check
    ov_errs = check_no_overrides()
    record("no_base_method_overrides", len(ov_errs) == 0, "; ".join(ov_errs) if ov_errs else "ok")

    data = np.load(probe_npz, allow_pickle=False)

    # 2. Spy on base-class execution path + input immutability on N=9, M=8 (48 pairs)
    calls = {"train_hook": 0, "log_prob_hook": 0, "rc_call": 0, "sel_biases": 0, "correction": 0}
    orig_train = Surface.train_hook
    orig_lp = Surface._log_prob
    orig_call = RCModel.__call__
    orig_biases = RCModelSelector._biases
    orig_corr = Planner.correction

    def spy_train(self, *a, **kw):
        calls["train_hook"] += 1
        return orig_train(self, *a, **kw)

    def spy_lp(self, *a, **kw):
        calls["log_prob_hook"] += 1
        return orig_lp(self, *a, **kw)

    def spy_call(self, *a, **kw):
        calls["rc_call"] += 1
        return orig_call(self, *a, **kw)

    def spy_biases(self, *a, **kw):
        calls["sel_biases"] += 1
        return orig_biases(self, *a, **kw)

    def spy_corr(self, *a, **kw):
        calls["correction"] += 1
        return orig_corr(self, *a, **kw)

    Surface.train_hook = spy_train
    Surface._log_prob = spy_lp
    RCModel.__call__ = spy_call
    RCModelSelector._biases = spy_biases
    Planner.correction = spy_corr

    try:
        cv_s0 = data["small_cv_0"].copy()
        exp_s0 = data["small_exp_0"].copy()
        cnt_s0 = data["small_cnt_0"].copy()
        ids_s0 = data["small_ids_0"].copy()
        ends_s0 = data["small_ends_0"].copy()

        snap = (cv_s0.tobytes(), exp_s0.tobytes(), cnt_s0.tobytes(), ids_s0.tobytes(), ends_s0.tobytes())
        out_s0_first = driver.run(cv_s0, exp_s0, cnt_s0, ids_s0, ends_s0)
        imm_ok = snap == (cv_s0.tobytes(), exp_s0.tobytes(), cnt_s0.tobytes(), ids_s0.tobytes(), ends_s0.tobytes())
    finally:
        Surface.train_hook = orig_train
        Surface._log_prob = orig_lp
        RCModel.__call__ = orig_call
        RCModelSelector._biases = orig_biases
        Planner.correction = orig_corr

    hook_ok = (
        calls["train_hook"] == 1
        and calls["rc_call"] >= 1
        and calls["sel_biases"] == 1
        and calls["correction"] == 1
        and calls["log_prob_hook"] >= 2
    )
    record("upstream_hook_call_chain", hook_ok, f"calls={calls}")
    record("input_immutability", imm_ok, "ok" if imm_ok else "driver inputs mutated in place")

    err_s0 = check_valid_planes(out_s0_first, 9, 8)
    record("small_grid_9x8_48pairs_valid", err_s0 is None, err_s0 or "ok")

    # 3. Intervening window + repeatability check on N=9, M=8 (<= 1e-10)
    out_s1 = driver.run(
        data["small_cv_1"].copy(),
        data["small_exp_1"].copy(),
        data["small_cnt_1"].copy(),
        data["small_ids_1"].copy(),
        data["small_ends_1"].copy(),
    )
    err_s1 = check_valid_planes(out_s1, 9, 8)
    out_s0_second = driver.run(
        data["small_cv_0"].copy(),
        data["small_exp_0"].copy(),
        data["small_cnt_0"].copy(),
        data["small_ids_0"].copy(),
        data["small_ends_0"].copy(),
    )
    rep_diff_s = float(np.max(np.abs(out_s0_first - out_s0_second)))
    record(
        "small_grid_repeatability_1e-10",
        err_s1 is None and rep_diff_s <= 1e-10,
        f"max_abs_diff={rep_diff_s:.3e}" + ("" if err_s1 is None else f"; win1_err={err_s1}"),
    )

    # 4. Subset & repeated _log_prob(..., batch_size=None) consistency (<= 1e-12) on N=9, M=8 AND N=21, M=20
    rng = np.random.default_rng(909)
    for tag, N, M, pfx in [("9x8", 9, 8, "small"), ("21x20", 21, 20, "large")]:
        cv = data[f"{pfx}_cv_0"].copy()
        exp = data[f"{pfx}_exp_0"].copy()
        cnt = data[f"{pfx}_cnt_0"].copy()
        ids = data[f"{pfx}_ids_0"].copy()
        ends = data[f"{pfx}_ends_0"].copy()

        x = np.column_stack([np.arange(N * M, dtype=np.float64), cv.reshape(N * M, 77)])
        ts = TrainSet(2, x[ids], ends)
        model = Surface(states=("free", "bound"))
        mass = np.asarray(model.train_hook(ts, cv, exp, cnt), dtype=np.float64)
        interior = x[M:-M]

        lp_full_1 = np.asarray(model._log_prob(interior, batch_size=None), dtype=np.float64)
        lp_full_2 = np.asarray(model._log_prob(interior, batch_size=None), dtype=np.float64)
        shape_ok = (
            mass.shape == (N - 2, M)
            and lp_full_1.shape == (len(interior), 1)
            and np.isfinite(lp_full_1).all()
        )
        max_err = float(np.max(np.abs(lp_full_1 - lp_full_2))) if shape_ok else float("inf")

        if shape_ok:
            # Single-row, reversed, and shuffled subset queries
            for sub_idx in [
                np.array([0]),
                np.array([len(interior) // 2]),
                np.arange(len(interior) - 1, -1, -1),
                rng.permutation(len(interior))[: max(5, len(interior) // 3)],
            ]:
                lp_sub = np.asarray(model._log_prob(interior[sub_idx], batch_size=None), dtype=np.float64)
                if lp_sub.shape != (len(sub_idx), 1) or not np.isfinite(lp_sub).all():
                    max_err = float("inf")
                    break
                max_err = max(max_err, float(np.max(np.abs(lp_sub - lp_full_1[sub_idx]))))

        record(
            f"log_prob_subset_consistency_{tag}_1e-12",
            shape_ok and max_err <= 1e-12,
            f"max_abs_diff={max_err:.3e}",
        )

    # 5. Repeatability on N=21, M=20 with intervening window (<= 1e-10)
    out_l0_a = driver.run(
        data["large_cv_0"].copy(),
        data["large_exp_0"].copy(),
        data["large_cnt_0"].copy(),
        data["large_ids_0"].copy(),
        data["large_ends_0"].copy(),
    )
    out_l1 = driver.run(
        data["large_cv_1"].copy(),
        data["large_exp_1"].copy(),
        data["large_cnt_1"].copy(),
        data["large_ids_1"].copy(),
        data["large_ends_1"].copy(),
    )
    out_l0_b = driver.run(
        data["large_cv_0"].copy(),
        data["large_exp_0"].copy(),
        data["large_cnt_0"].copy(),
        data["large_ids_0"].copy(),
        data["large_ends_0"].copy(),
    )
    err_l0 = check_valid_planes(out_l0_a, 21, 20)
    err_l1 = check_valid_planes(out_l1, 21, 20)
    rep_diff_l = float(np.max(np.abs(out_l0_a - out_l0_b)))
    record(
        "large_grid_21x20_repeatability_1e-10",
        err_l0 is None and err_l1 is None and rep_diff_l <= 1e-10,
        f"max_abs_diff={rep_diff_l:.3e}",
    )

    with open(report_json, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)


if __name__ == "__main__":
    main()
