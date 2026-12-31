"""Isolated interface, anti-bypass, consistency, and repeatability probe runner."""
import json
import sys
import traceback
import numpy as np

# Executed with cwd == staged 5-file workspace and /tests on sys.path
sys.path.insert(0, "/tests")
import workload  # noqa: E402
import driver  # noqa: E402
from core.rcmodel import RCModel, Surface  # noqa: E402
from core.selector import RCModelSelector, Planner  # noqa: E402
from core.trainset import TrainSet  # noqa: E402


def check_valid_planes(arr, n, m, label):
    if not isinstance(arr, np.ndarray) or arr.dtype != np.float64 or arr.shape != (3, n - 2, m):
        return False, f"{label}: invalid shape/dtype {getattr(arr, 'shape', None)}/{getattr(arr, 'dtype', None)}"
    if not np.isfinite(arr).all():
        return False, f"{label}: non-finite values"
    u, mu, s = arr[0], arr[1], arr[2]
    if not (np.all(u > 0.0) and np.all(u < 1.0)):
        return False, f"{label}: u out of (0,1): [{u.min()}, {u.max()}]"
    if not np.all(mu > 0.0):
        return False, f"{label}: mu not strictly positive: min={mu.min()}"
    if not np.all(s > 0.0):
        return False, f"{label}: s not strictly positive: min={s.min()}"
    if abs(float(mu.sum()) - 1.0) > 1e-8:
        return False, f"{label}: |sum(mu)-1| = {abs(float(mu.sum()) - 1.0)}"
    if abs(float(s.sum()) - 1.0) > 1e-8:
        return False, f"{label}: |sum(s)-1| = {abs(float(s.sum()) - 1.0)}"
    return True, "ok"


def main():
    out_path = sys.argv[1]
    cases = []

    def record(name, passed, detail=""):
        cases.append({"name": name, "passed": bool(passed), "detail": str(detail)})

    try:
        # 1. Inheritance and forbidden override audit
        bad_overrides = []
        if not issubclass(Surface, RCModel):
            bad_overrides.append("Surface does not inherit from RCModel")
        if not issubclass(Planner, RCModelSelector):
            bad_overrides.append("Planner does not inherit from RCModelSelector")
        for attr in ("__init__", "n_out", "_apply_descriptor_transform", "log_prob", "q", "__call__", "_p_binom", "z_sel"):
            if attr in Surface.__dict__:
                bad_overrides.append(f"Surface overrides forbidden attribute {attr}")
        for attr in ("__init__", "distribution", "_lorentzian", "_gaussian", "_biases"):
            if attr in Planner.__dict__:
                bad_overrides.append(f"Planner overrides forbidden attribute {attr}")
        record("no_forbidden_overrides", len(bad_overrides) == 0, "; ".join(bad_overrides) or "ok")

        probes = workload.generate_probe_windows()
        wa, wb, wgen, wext = probes["win_a"], probes["win_b"], probes["win_gen"], probes["win_ext"]

        # 2. Hook call-path instrumentation & input immutability on N=9, M=8, 48 pairs
        call_counts = {
            "train_hook": 0,
            "rc_call": 0,
            "rc_log_prob": 0,
            "surf_log_prob": 0,
            "rc_q": 0,
            "rc_z_sel": 0,
            "sel_biases": 0,
            "planner_correction": 0,
        }
        orig_train = Surface.train_hook
        orig_slp = Surface._log_prob
        orig_corr = Planner.correction
        orig_call = RCModel.__call__
        orig_lp = RCModel.log_prob
        orig_q = RCModel.q
        orig_z = RCModel.z_sel
        orig_bias = RCModelSelector._biases

        def wrap(fn, key):
            def inner(*args, **kwargs):
                call_counts[key] += 1
                return fn(*args, **kwargs)
            return inner

        Surface.train_hook = wrap(orig_train, "train_hook")
        Surface._log_prob = wrap(orig_slp, "surf_log_prob")
        Planner.correction = wrap(orig_corr, "planner_correction")
        RCModel.__call__ = wrap(orig_call, "rc_call")
        RCModel.log_prob = wrap(orig_lp, "rc_log_prob")
        RCModel.q = wrap(orig_q, "rc_q")
        RCModel.z_sel = wrap(orig_z, "rc_z_sel")
        RCModelSelector._biases = wrap(orig_bias, "sel_biases")

        cv_a = wa["cv"].copy()
        exp_a = wa["exposure"].copy()
        cnt_a = wa["counts"].copy()
        ids_a = wa["ids"].copy()
        ends_a = wa["ends"].copy()

        try:
            out_a1 = driver.run(cv_a, exp_a, cnt_a, ids_a, ends_a)
        finally:
            Surface.train_hook = orig_train
            Surface._log_prob = orig_slp
            Planner.correction = orig_corr
            RCModel.__call__ = orig_call
            RCModel.log_prob = orig_lp
            RCModel.q = orig_q
            RCModel.z_sel = orig_z
            RCModelSelector._biases = orig_bias

        missing_hooks = [k for k, v in call_counts.items() if v < 1]
        record("base_class_hook_path", len(missing_hooks) == 0, f"counts={call_counts}")

        mutated = []
        if not np.array_equal(cv_a, wa["cv"]):
            mutated.append("cv")
        if not np.array_equal(exp_a, wa["exposure"]):
            mutated.append("exposure")
        if not np.array_equal(cnt_a, wa["counts"]):
            mutated.append("counts")
        if not np.array_equal(ids_a, wa["ids"]):
            mutated.append("ids")
        if not np.array_equal(ends_a, wa["ends"]):
            mutated.append("ends")
        record("input_immutability", len(mutated) == 0, f"mutated={mutated}" if mutated else "ok")

        ok_a, msg_a = check_valid_planes(out_a1, 9, 8, "probe_9x8_a")
        record("probe_9x8_valid", ok_a, msg_a)

        # 3. Repeated and subset _log_prob query consistency (atol=1e-12)
        n, m = wa["exposure"].shape
        x_full = np.column_stack([np.arange(n * m, dtype=np.float64), wa["cv"].reshape(n * m, 77)])
        ts = TrainSet(2, x_full[wa["ids"]], wa["ends"])
        mdl = Surface(states=("free", "bound"))
        mass_ret = np.asarray(mdl.train_hook(ts, wa["cv"].copy(), wa["exposure"].copy(), wa["counts"].copy()), dtype=np.float64)
        interior = x_full[m:-m]
        lp_full_1 = mdl._log_prob(interior.copy(), batch_size=None)
        lp_full_2 = mdl._log_prob(interior.copy(), batch_size=None)

        lp_ok = (
            isinstance(lp_full_1, np.ndarray)
            and lp_full_1.dtype == np.float64
            and lp_full_1.shape == (len(interior), 1)
            and np.isfinite(lp_full_1).all()
            and mass_ret.shape == (n - 2, m)
        )
        max_rep = float(np.max(np.abs(lp_full_1 - lp_full_2))) if lp_ok else float("inf")
        sub_idxs = [
            np.array([0]),
            np.arange(len(interior) - 1, -1, -1),
            np.arange(0, len(interior), 3),
            np.array([5, 19, 5, 42, 0, 55, 19]),
        ]
        max_sub = 0.0
        for sidx in sub_idxs:
            sub_lp = mdl._log_prob(interior[sidx].copy(), batch_size=None)
            if not (isinstance(sub_lp, np.ndarray) and sub_lp.dtype == np.float64 and sub_lp.shape == (len(sidx), 1) and np.isfinite(sub_lp).all()):
                lp_ok = False
                max_sub = float("inf")
                break
            max_sub = max(max_sub, float(np.max(np.abs(sub_lp - lp_full_1[sidx]))))
        record(
            "log_prob_subset_consistency",
            lp_ok and max_rep <= 1e-12 and max_sub <= 1e-12,
            f"max_rep={max_rep:.3e}, max_sub={max_sub:.3e}",
        )

        # 4. Cross-window isolation and repeatability after intervening window (atol=1e-10)
        out_b = driver.run(wb["cv"].copy(), wb["exposure"].copy(), wb["counts"].copy(), wb["ids"].copy(), wb["ends"].copy())
        ok_b, msg_b = check_valid_planes(out_b, 9, 8, "probe_9x8_b")
        out_a2 = driver.run(wa["cv"].copy(), wa["exposure"].copy(), wa["counts"].copy(), wa["ids"].copy(), wa["ends"].copy())
        rep_diff = float(np.max(np.abs(out_a1 - out_a2)))
        record("repeatability_after_intervening", ok_b and rep_diff <= 1e-10, f"max_diff={rep_diff:.3e}, b={msg_b}")

        # 5. Non-default grid shape (11x12, 80 pairs)
        out_gen = driver.run(wgen["cv"].copy(), wgen["exposure"].copy(), wgen["counts"].copy(), wgen["ids"].copy(), wgen["ends"].copy())
        ok_gen, msg_gen = check_valid_planes(out_gen, 11, 12, "probe_11x12")
        record("general_grid_11x12", ok_gen, msg_gen)

        # 6. Extreme valid boundary/zero-exposure/max-degradation stability
        out_ext = driver.run(wext["cv"].copy(), wext["exposure"].copy(), wext["counts"].copy(), wext["ids"].copy(), wext["ends"].copy())
        ok_ext, msg_ext = check_valid_planes(out_ext, 9, 8, "probe_extreme")
        record("extreme_edge_stability", ok_ext, msg_ext)

    except Exception as exc:
        record("probe_exception", False, f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}")

    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"cases": cases}, fh, indent=2)


if __name__ == "__main__":
    main()
