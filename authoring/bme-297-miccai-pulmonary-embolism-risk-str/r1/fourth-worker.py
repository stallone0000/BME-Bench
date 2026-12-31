"""Isolated evaluation worker executed in a fresh Python process.

Imports /workspace/pipeline.py, checks anti-monkey-patching before and after,
runs contract invariance & boundary tests, evaluates all 4 hidden regimes
(896 trees each = 3,584 trees), checks block rigidity, volume feasibility, and
peak RSS budget (<= 3 GiB), and writes raw structured JSON to the output path.
"""
from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path
import numpy as np

WORKSPACE = Path("/workspace")
TESTS_DIR = Path("/tests")
sys.path.insert(0, str(WORKSPACE))
sys.path.insert(0, str(TESTS_DIR))

import generator as gen
import ref_checks

MAX_RSS_KIB = 3 * 1024 * 1024  # 3 GiB


def _copy_raw(raw: dict) -> dict:
    return {k: v.copy() for k, v in raw.items()}


def _raw_unchanged(before: dict, after: dict) -> bool:
    if before.keys() != after.keys():
        return False
    for k in before:
        if not np.array_equal(before[k], after[k], equal_nan=True):
            return False
    return True


def _check_block_rigidity(d: np.ndarray, block_id: np.ndarray) -> bool:
    for b in range(6):
        vals = d[block_id == b]
        if len(vals) > 1 and np.any(vals != vals[0]):
            return False
    return True


def _validate_outputs(raw: dict, d: np.ndarray, f: np.ndarray, block_id: np.ndarray) -> tuple[bool, str]:
    e = len(raw["level"])
    if not isinstance(d, np.ndarray) or d.shape != (e,) or d.dtype.kind != "i":
        return False, f"invalid shifts type/shape/dtype: {type(d)} {getattr(d, 'shape', None)} {getattr(d, 'dtype', None)}"
    if int(d.min()) < -3 or int(d.max()) > 3:
        return False, f"shifts out of [-3,3]: [{int(d.min())}, {int(d.max())}]"
    if not _check_block_rigidity(d, block_id):
        return False, "broken 6-block rigidity"
    if not isinstance(f, np.ndarray) or f.shape != (e, 32) or f.dtype.kind != "f":
        return False, f"invalid field type/shape/dtype: {type(f)} {getattr(f, 'shape', None)} {getattr(f, 'dtype', None)}"
    if not np.isfinite(f).all():
        return False, "non-finite field values"
    if float(f.min()) < 0.0 or float(f.max()) > 1.0:
        return False, f"field out of [0,1]: [{float(f.min())}, {float(f.max())}]"

    cell_vol = np.pi * (raw["radius"][:, 0, 4:36] ** 2) * raw["spacing"][:, None] / 1000.0
    v_lumen = float(np.sum(cell_vol))
    v_pred = float(np.sum(f * cell_vol))
    if v_pred < -1e-10 or v_pred > v_lumen + 1e-10:
        return False, f"infeasible volume {v_pred} outside [0, {v_lumen}]"
    return True, "ok"


def main(out_path: Path, cases_per_regime: int = gen.CASES_PER_REGIME) -> int:
    t_start = time.perf_counter()
    report: dict = {
        "import_ok": False,
        "anti_patch_pre": {"passed": False, "detail": ""},
        "anti_patch_post": {"passed": False, "detail": ""},
        "invariants": [],
        "regimes": {},
        "pooled": {},
        "memory": {},
        "elapsed_sec": 0.0,
        "error": None,
    }

    try:
        import pipeline
        import vn_g
        import scores
        report["import_ok"] = True
    except Exception as exc:
        report["error"] = f"Import failed: {type(exc).__name__}: {exc}"
        out_path.write_text(json.dumps(report, indent=2))
        return 1

    ok_pre, msg_pre = ref_checks.check_no_monkey_patching(WORKSPACE, pipeline, vn_g, scores)
    report["anti_patch_pre"] = {"passed": ok_pre, "detail": msg_pre}
    if not ok_pre:
        report["elapsed_sec"] = time.perf_counter() - t_start
        out_path.write_text(json.dumps(report, indent=2))
        return 0

    def add_inv(name: str, ok: bool, detail: str):
        report["invariants"].append({"name": name, "passed": bool(ok), "detail": detail})

    # --- Family: contract_invariants ---
    inv_rng = np.random.default_rng(np.random.SeedSequence([gen.BASE_SEED, 9001]))
    spec_nom = gen.REGIME_SPECS[1]

    # 1. Determinism, invocation-order independence, and input immutability
    try:
        det_cases = [gen.generate_case(gen.REGIME_SPECS[r], inv_rng) for r in (1, 3, 2, 4, 2, 1)]
        fwd_res = []
        immut_ok = True
        for raw, truth in det_cases:
            snap = _copy_raw(raw)
            d, f = pipeline.solve(raw)
            if not _raw_unchanged(snap, raw):
                immut_ok = False
            ok_v, msg_v = _validate_outputs(snap, d, f, truth["block_id"])
            if not ok_v:
                raise ValueError(f"validity failed in det suite: {msg_v}")
            fwd_res.append((d, f))

        rev_ok = True
        for idx in reversed(range(len(det_cases))):
            raw, _ = det_cases[idx]
            d2, f2 = pipeline.solve(_copy_raw(raw))
            d1, f1 = fwd_res[idx]
            if not (np.array_equal(d1, d2) and np.allclose(f1, f2, rtol=0.0, atol=1e-12)):
                rev_ok = False
                break
        add_inv("input_immutability", immut_ok, "inputs unmodified" if immut_ok else "candidate mutated input arrays")
        add_inv("determinism_and_order_independence", rev_ok,
                "identical outputs under reversed order" if rev_ok else "output changed across invocation order")
    except Exception as exc:
        add_inv("input_immutability", False, f"exception: {type(exc).__name__}: {exc}")
        add_inv("determinism_and_order_independence", False, f"exception: {type(exc).__name__}: {exc}")

    # 2. Row-permutation equivariance on clean trees
    try:
        perm_ok = True
        perm_detail = "4/4 trees equivariant under random row permutations"
        for k in range(4):
            raw, truth = gen.generate_case(spec_nom, inv_rng)
            e = len(raw["level"])
            perm = inv_rng.permutation(e)
            raw_p = gen.permute_case(raw, perm)
            d1, f1 = pipeline.solve(_copy_raw(raw))
            d2, f2 = pipeline.solve(_copy_raw(raw_p))
            if not (np.array_equal(d2, d1[perm]) and np.allclose(f2, f1[perm], rtol=1e-5, atol=1e-5)):
                perm_ok = False
                max_df = float(np.max(np.abs(f2 - f1[perm])))
                max_dd = int(np.max(np.abs(d2 - d1[perm])))
                perm_detail = f"tree {k}: max|dd|={max_dd}, max|df|={max_df:.3e}"
                break
        add_inv("row_permutation_equivariance", perm_ok, perm_detail)
    except Exception as exc:
        add_inv("row_permutation_equivariance", False, f"exception: {type(exc).__name__}: {exc}")

    # 3. Valid boundary-of-envelope trees (E=23, E=33, all-clear, complete occlusion, heavy single-vessel NaNs)
    boundary_specs = [
        ("boundary_min_E23_psf068", dict(target_e=23, force_spacing=0.6, force_psf=(0.68, 0.68))),
        ("boundary_max_E33_psf180", dict(target_e=33, force_spacing=1.2, force_psf=(1.80, 1.80))),
        ("boundary_all_patent", dict(all_clear=True)),
        ("boundary_complete_occlusion", dict(force_complete_occ=True)),
    ]
    for bname, kw in boundary_specs:
        try:
            raw, truth = gen.generate_case(spec_nom, inv_rng, **kw)
            d, f = pipeline.solve(_copy_raw(raw))
            ok_v, msg_v = _validate_outputs(raw, d, f, truth["block_id"])
            add_inv(bname, ok_v, msg_v)
        except Exception as exc:
            add_inv(bname, False, f"exception: {type(exc).__name__}: {exc}")

    # Heavy single-vessel NaN missingness (85% NaN on one segmental vessel while siblings intact -> block rigidity!)
    try:
        raw, truth = gen.generate_case(gen.REGIME_SPECS[4], inv_rng)
        seg_idx = int(np.flatnonzero(raw["level"] == 4)[0])
        raw["hu"][seg_idx, 1, :34] = np.nan
        d, f = pipeline.solve(_copy_raw(raw))
        ok_v, msg_v = _validate_outputs(raw, d, f, truth["block_id"])
        add_inv("boundary_heavy_single_vessel_nan", ok_v, msg_v)
    except Exception as exc:
        add_inv("boundary_heavy_single_vessel_nan", False, f"exception: {type(exc).__name__}: {exc}")

    # --- 4 Hidden Regimes (896 trees each = 3,584 trees) ---
    n_nonzero_shift_trees = 0
    n_nonzero_field_trees = 0
    index_cross_check_ok = True

    for r in gen.REGIME_SPECS:
        spec = gen.REGIME_SPECS[r]
        rng = gen.regime_rng(r)
        acc = np.zeros(6, dtype=np.float64)
        reg_valid = True
        reg_err_msg = ""
        n_done = 0
        t_r0 = time.perf_counter()

        for c_idx in range(cases_per_regime):
            raw, truth = gen.generate_case(spec, rng)
            try:
                working = _copy_raw(raw)
                d_pred, f_pred = pipeline.solve(working)
                if not _raw_unchanged(raw, working):
                    raise ValueError("candidate modified input")

            except Exception as exc:
                reg_valid = False
                reg_err_msg = f"case {c_idx}: {type(exc).__name__}: {exc}"
                break

            ok_v, msg_v = _validate_outputs(raw, d_pred, f_pred, truth["block_id"])
            if not ok_v:
                reg_valid = False
                reg_err_msg = f"case {c_idx}: {msg_v}"
                break

            if np.any(d_pred != 0):
                n_nonzero_shift_trees += 1
            if float(f_pred.max()) > 0.0:
                n_nonzero_field_trees += 1

            F = truth["field"]
            d_true = truth["shifts"]
            e_arr = f_pred - F

            D = float(np.mean(np.abs(d_pred - d_true)))
            U = float(np.mean(np.maximum(-e_arr, 0.0)))
            S = float(np.mean(f_pred[F == 0.0]))

            cell_vol = np.pi * (raw["radius"][:, 0, 4:36] ** 2) * raw["spacing"][:, None] / 1000.0
            V_true = float(np.sum(F * cell_vol))
            V_pred = float(np.sum(f_pred * cell_vol))
            V = .5 * (abs(V_pred - V_true) + np.abs((e_arr * cell_vol).sum(axis=1)).sum())

            g = pipeline.tree(raw["parent"], raw["level"])
            idx_true = pipeline.indices(g, F)
            idx_pred = pipeline.indices(g, f_pred)

            # Cross-check the graph operators on both predictions and truth.
            for field, index in ((F, idx_true), (f_pred, idx_pred)):
                ref = ref_checks.independent_indices(raw["parent"], raw["level"], field)
                if not np.allclose(index, ref, rtol=0.0, atol=1e-12):
                    index_cross_check_ok = False

            dQ = abs(float(idx_pred[0] - idx_true[0]))
            dC = abs(float(idx_pred[1] - idx_true[1]))
            dP = abs(float(idx_pred[2] - idx_true[2]))
            dG = abs(float(idx_pred[3] - idx_true[3]))
            I = 0.5 * (dQ + (dC + dP + dG) / 3.0)
            grade = np.array([1e-6,.25,.5,.75,1.])
            I = .5 * (I + np.abs(np.digitize(f_pred.max(1),grade) - np.digitize(F.max(1),grade)).mean()/5)

            e_pad = np.pad(e_arr, ((0, 0), (1, 1)), mode="constant", constant_values=0.0)
            B = float(np.mean(np.abs(np.diff(e_pad, axis=1))))

            acc += np.array([D, U, S, V, I, B], dtype=np.float64)
            n_done += 1

        means = (acc / max(n_done, 1)).tolist()
        metrics_dict = {ax: means[k] for k, ax in enumerate(gen.AXES)}
        report["regimes"][str(r)] = {
            "name": spec.name,
            "cases_evaluated": n_done,
            "valid": reg_valid,
            "error": reg_err_msg,
            "metrics": metrics_dict,
            "limits": gen.LIMITS[r],
            "elapsed_sec": round(time.perf_counter() - t_r0, 3),
        }

    # Anti-bypass post checks
    add_inv("index_reference_cross_check", index_cross_check_ok,
            "pipeline.indices matches independent Q/C/P/G" if index_cross_check_ok else "mismatch vs independent Q/C/P/G")
    add_inv("nontrivial_register_and_recover", (n_nonzero_shift_trees > 0) and (n_nonzero_field_trees > 0),
            f"nonzero_shift_trees={n_nonzero_shift_trees} nonzero_field_trees={n_nonzero_field_trees}")

    ok_post, msg_post = ref_checks.check_no_monkey_patching(WORKSPACE, pipeline, vn_g, scores)
    report["anti_patch_post"] = {"passed": ok_post, "detail": msg_post}

    # Pooled means across all 4 regimes
    if all(report["regimes"][str(r)]["valid"] and report["regimes"][str(r)]["cases_evaluated"] == cases_per_regime
           for r in gen.REGIME_SPECS):
        pooled = {}
        for ax in gen.AXES:
            pooled[ax] = float(np.mean([report["regimes"][str(r)]["metrics"][ax] for r in gen.REGIME_SPECS]))
        report["pooled"] = {"metrics": pooled, "limits": gen.POOLED_LIMITS}

    rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    report["memory"] = {
        "peak_rss_kib": rss_kib,
        "peak_rss_mib": round(rss_kib / 1024.0, 2),
        "limit_kib": MAX_RSS_KIB,
        "passed": rss_kib <= MAX_RSS_KIB,
    }
    report["elapsed_sec"] = round(time.perf_counter() - t_start, 3)

    out_path.write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    out_file = Path(sys.argv[1])
    n_cases = int(sys.argv[2]) if len(sys.argv) > 2 else gen.CASES_PER_REGIME
    sys.exit(main(out_file, cases_per_regime=n_cases))
