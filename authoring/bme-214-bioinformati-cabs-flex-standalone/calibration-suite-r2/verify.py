"""Independent blind verifier for the conformer archive serial fractionation task."""

import argparse
import contextlib
import hashlib
import io
import json
import os
import pathlib
import resource
import shutil
import sys
import time
import traceback

import numpy as np
from scipy.optimize import brentq

from regimes import (
    REGIME_SPECS,
    generate_direct_profile_cases,
    generate_interface_edge_cases,
    generate_scored_regime_case,
    random_proper_rotation,
)


FIXED_FILE_HASHES = {
    "pipeline.py": "144949fac849984d3133c2b6d255b5d56661b741deb42f2f02625e4605fcc891",
    "utils.py": "422ce8fc6a659e61106bb6b5f604af87433febdce7e5d21c19b907be3a0d006c",
    "cmap.py": "f77a1eb5c745e2a5f3cca1b97c80e4b25141476be4fc3f084715ee2621b13ca5",
}

EDIT_MARKER = b"    # EDIT BELOW\n"

EDITABLE_PREFIX_SPECS = {
    "cluster.py": (
        1128,
        "c6b1922601a280941c9932fe4f51c4170cc1418ae07fbe153969dc27c221610f",
    ),
    "trajectory.py": (
        2594,
        "d715b4a94aa3bfef89a0f37d1d9795f93e6ac720bdd4a1cd2eed9f85bc84c38f",
    ),
}

STAGED_FILES = ("pipeline.py", "utils.py", "cmap.py", "cluster.py", "trajectory.py")

AXES = ("position", "excursion", "covariance", "contact", "process")

POOLED_LIMITS = {
    "position": 0.0533,
    "excursion": 0.0400,
    "covariance": 0.0666,
    "contact": 0.1339,
    "process": 0.001112,
}

REGIME_LIMITS = {
    "position": 0.0542,
    "excursion": 0.0408,
    "covariance": 0.0679,
    "contact": 0.1358,
    "process": 0.001130,
}

from phantoms import REPEATS as CASES_PER_REGIME
MAX_RSS_KIB = 3 * 1024 * 1024  # 3 GiB


def ref_kabsch_align(coords, reference, confidence):
    """Independent weighted Kabsch rigid superimposition of (F, N, 3) onto reference."""
    coords_flat = np.asarray(coords, dtype=np.float64).reshape(-1, len(reference), 3)
    target = np.asarray(reference, dtype=np.float64)
    w = np.asarray(confidence, dtype=np.float64)
    t_com = np.average(target, axis=0, weights=w)
    t_centered = target - t_com
    wt = w * t_centered.T  # (3, N)
    aligned = np.empty_like(coords_flat, dtype=np.float64)
    for idx in range(coords_flat.shape[0]):
        q = coords_flat[idx]
        q_com = np.average(q, axis=0, weights=w)
        q_centered = q - q_com
        cov = np.dot(wt, q_centered)
        v, _, vh = np.linalg.svd(cov)
        d = np.identity(3)
        if np.linalg.det(cov) < 0.0:
            d[2, 2] = -1.0
        rot = np.dot(np.dot(vh.T, d), v.T)
        aligned[idx] = np.dot(q_centered, rot) + t_com
    return aligned


def ref_contacts(aligned_flat, cutoff):
    """Independent binary contact array (F, P) for pairs (i, j) with j - i >= 4."""
    n_res = aligned_flat.shape[1]
    iu, ju = np.triu_indices(n_res, 4)
    diff = aligned_flat[:, iu, :] - aligned_flat[:, ju, :]
    dist = np.sqrt(np.sum(diff * diff, axis=-1))
    return (dist < float(cutoff)).astype(np.float64)


def ref_fractions(weights, bias, contacts):
    from scipy.spatial.distance import pdist, squareform
    n = int((7 + np.sqrt(1 + 8*contacts.shape[1])) / 2)
    kernel = np.exp(-squareform(pdist(contacts, 'cityblock')) / (.65*n))
    p = weights / weights.sum()
    m = np.vstack((p, np.zeros_like(p)))
    collection, logs = [], []
    for alpha, tau in ((.35,.45), (.48,.90)):
        transition = tau * kernel * p[None,:]
        transition += np.diag(1-transition.sum(axis=1))
        for b, probe in zip(bias, np.roll(bias,-1,axis=0)):
            rate = (.8 / (1 + 1/probe)) * np.exp(-contacts.sum(1)/n)
            tagged = -np.expm1(-rate)*m[0]
            m += np.stack((-tagged,tagged))
            aff = np.array([b, np.sqrt(b)*3])
            def residual(z):
                return (m * (1/(1+np.exp(-z)/aff))).sum() - alpha
            z = brentq(residual, -40, 40, xtol=1.e-14)
            logs.append(z)
            collection.append(m/(1+np.exp(-z)/aff))
            free = m/(1+np.exp(z)*aff)
            m = (free/free.sum()) @ transition
    rows = np.array(collection+[m])
    y = rows.sum(axis=2)
    conditional = rows.reshape(-1,len(p))/y.reshape(-1,1)
    return conditional, np.array(logs), y[:,1]/y.sum(axis=1)


def ref_profiles(coords_any, probs):
    """Independent M (B,N,3), A (B,N), D (B,N,N) computation."""
    probs_arr = np.asarray(probs, dtype=np.float64)
    coords_arr = np.asarray(coords_any, dtype=np.float64)
    n_res = coords_arr.shape[-2]
    y = coords_arr.reshape(-1, n_res, 3)
    B = probs_arr.shape[0]
    M = np.einsum("bf,fnd->bnd", probs_arr, y)
    A = np.empty((B, n_res), dtype=np.float64)
    D = np.empty((B, n_res, n_res), dtype=np.float64)
    for b in range(B):
        w = probs_arr[b]
        disp = y - M[b][None, :, :]
        norms = np.sqrt(np.sum(disp * disp, axis=-1))
        A[b] = w @ norms
        sw = np.sqrt(np.maximum(w, 0.0))[:, None, None]
        wdisp = (disp * sw).transpose(1, 0, 2).reshape(n_res, -1)
        D[b] = wdisp @ wdisp.T
    return M, A, D


def unpack_flat_output(flat, k, S, n_res):
    B = 4 * S + 2
    P = (n_res - 4) * (n_res - 3) // 2
    expected_len = k + k + B * n_res * 3 + B * n_res + B * n_res * n_res + B * P + (B - 1)
    arr = np.asarray(flat)
    if arr.ndim != 1 or arr.size != expected_len:
        raise ValueError(f"Expected 1D array of len {expected_len}, got shape {arr.shape}")
    if not np.isrealobj(arr) or not np.all(np.isfinite(arr)):
        raise ValueError("Output contains non-real or non-finite values")
    arr = arr.astype(np.float64, copy=False)
    off = 0
    ids_f = arr[off : off + k]
    off += k
    u = arr[off : off + k]
    off += k
    M = arr[off : off + B * n_res * 3].reshape(B, n_res, 3)
    off += B * n_res * 3
    A = arr[off : off + B * n_res].reshape(B, n_res)
    off += B * n_res
    D = arr[off : off + B * n_res * n_res].reshape(B, n_res, n_res)
    off += B * n_res * n_res
    H = arr[off : off + B * P].reshape(B, P)
    off += B * P
    L = arr[off : off + B//2 - 1]
    Y = arr[-(B//2):]
    return ids_f, u, M, A, D, H, L, Y


def validate_and_reconstruct(case, flat_out, stdout_text, pre_aligned=None, pre_contacts=None):
    """Verify stdout, ids, weights, replica inventory, and independent reconstruction <= 1e-7."""
    if stdout_text:
        return False, f"unexpected stdout emitted ({len(stdout_text)} chars)", None

    ref = case["reference"]
    conf = case["confidence"]
    coords = case["coordinates"]
    cutoff = case["cutoff"]
    base = case["base"]
    bias = case["bias"]
    k = int(case["k"])
    R, T, n_res, _ = coords.shape
    F = R * T
    S = bias.shape[0]

    try:
        ids_f, u, M, A, D, H, L, Y = unpack_flat_output(flat_out, k, S, n_res)
    except Exception as exc:
        return False, f"unpack failed: {exc}", None

    if not np.all(ids_f == np.floor(ids_f)):
        return False, "returned ids are not exact integer values", None
    ids = ids_f.astype(np.int64)
    if np.any(ids < 0) or np.any(ids >= F):
        return False, f"ids out of range [0, {F})", None
    if np.unique(ids).size != k:
        return False, "ids are not distinct", None

    if np.any(u <= 0.0):
        return False, f"weights not strictly positive (min={float(u.min()):.3e})", None
    if abs(float(u.sum()) - 1.0) > 1e-9:
        return False, f"weights sum deviation {abs(float(u.sum()) - 1.0):.3e} > 1e-9", None

    # Replica mass conservation
    rep_ids = ids // T
    max_rep_err = 0.0
    for r in range(R):
        arch_mass = float(u[rep_ids == r].sum())
        full_mass = float(base[r * T : (r + 1) * T].sum())
        err = abs(arch_mass - full_mass)
        if err > max_rep_err:
            max_rep_err = err
    if max_rep_err > 1e-9:
        return False, f"replica mass conservation failed (max_err={max_rep_err:.3e} > 1e-9)", None

    # Independent reconstruction from raw inputs + ids + u
    aligned = pre_aligned if pre_aligned is not None else ref_kabsch_align(coords, ref, conf)
    contacts = pre_contacts if pre_contacts is not None else ref_contacts(aligned, cutoff)
    W_rec, L_rec, Y_rec = ref_fractions(u, bias[:, ids], contacts[ids])
    M_rec, A_rec, D_rec = ref_profiles(aligned[ids], W_rec)
    H_rec = W_rec @ contacts[ids]

    errs = {
        "M": float(np.max(np.abs(M - M_rec))),
        "A": float(np.max(np.abs(A - A_rec))),
        "D": float(np.max(np.abs(D - D_rec))),
        "H": float(np.max(np.abs(H - H_rec))),
        "Y": float(np.max(np.abs(Y - Y_rec))),
        "L": float(np.max(np.abs(L - L_rec))),
    }
    worst_name = max(errs, key=errs.get)
    if errs[worst_name] > 1e-7:
        return (
            False,
            f"independent reconstruction mismatch on {worst_name}: {errs[worst_name]:.3e} > 1e-7",
            None,
        )

    return True, "ok", {
        "ids": ids,
        "u": u,
        "M": M_rec,
        "A": A_rec,
        "D": D_rec,
        "H": H_rec,
        "Y": Y_rec,
        "L": L_rec,
        "aligned": aligned,
        "contacts": contacts,
        "max_rec_err": errs[worst_name],
        "max_rep_err": max_rep_err,
    }


def compute_trajectory_errors(aligned, contacts, base, bias, arch_rec):
    W_f, L_f, Y_f = ref_fractions(base, bias, contacts)
    M_f, A_f, D_f = ref_profiles(aligned, W_f)
    H_f = W_f @ contacts

    B = W_f.shape[0]
    e_pos = e_exc = e_cov = e_con = 0.0
    for b in range(B):
        V = float(np.trace(D_f[b]))
        J = float(np.sum(H_f[b] * (1.0 - H_f[b])))
        if V <= 0.0 or J <= 0.0:
            raise RuntimeError(f"Degenerate full ensemble denominator V={V}, J={J}")
        e_pos += float(np.sum((arch_rec["M"][b] - M_f[b]) ** 2)) / V
        e_exc += float(np.sum((arch_rec["A"][b] - A_f[b]) ** 2)) / V
        e_cov += float(np.sum((arch_rec["D"][b] - D_f[b]) ** 2)) / (V * V)
        e_con += float(np.sum((arch_rec["H"][b] - H_f[b]) ** 2)) / J
    e_pos /= B
    e_exc /= B
    e_cov /= B
    e_con /= B
    e_act = float(np.mean((arch_rec["L"] - L_f) ** 2) + 16*np.mean((arch_rec["Y"] - Y_f)**2))
    return {
        "position": e_pos,
        "excursion": e_exc,
        "covariance": e_cov,
        "contact": e_con,
        "process": e_act,
    }


def run_analyze_checked(pipeline_mod, case, check_immutability=False):
    ref = case["reference"].copy()
    conf = case["confidence"].copy()
    coords = case["coordinates"].copy()
    base = case["base"].copy()
    bias = case["bias"].copy()
    cutoff = float(case["cutoff"])
    k = int(case["k"])

    if check_immutability:
        ref_b = ref.tobytes()
        conf_b = conf.tobytes()
        coords_b = coords.tobytes()
        base_b = base.tobytes()
        bias_b = bias.tobytes()

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = pipeline_mod.analyze(ref, conf, coords, cutoff, base, bias, k)
    stdout_text = buf.getvalue()

    if check_immutability:
        if (
            ref.tobytes() != ref_b
            or conf.tobytes() != conf_b
            or coords.tobytes() != coords_b
            or base.tobytes() != base_b
            or bias.tobytes() != bias_b
        ):
            raise RuntimeError("input arrays were mutated by pipeline.analyze")
    return out, stdout_text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--workdir", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-reward", required=True)
    args = parser.parse_args()

    t_start = time.monotonic()
    ws = pathlib.Path(args.workspace)
    staged_dir = pathlib.Path(args.workdir) / "staged"
    staged_dir.mkdir(parents=True, exist_ok=True)

    cases_log = []
    families = {}

    def record_case(family, name, passed, detail=""):
        cases_log.append(
            {"family": family, "name": name, "passed": bool(passed), "detail": str(detail)}
        )
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    def finalize(extra_metrics=None):
        total = len(cases_log)
        passed = sum(1 for c in cases_log if c["passed"])
        failed = total - passed
        reward = 1.0 if (total > 0 and failed == 0) else 0.0
        elapsed = time.monotonic() - t_start
        rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        payload = {
            "counts": {"total": total, "pass": passed, "fail": failed},
            "reward": reward,
            "elapsed_sec": round(elapsed, 3),
            "peak_rss_mib": round(rss_kib / 1024.0, 2),
            "families": families,
            "metrics": extra_metrics or {},
            "cases": cases_log,
        }
        out_json = pathlib.Path(args.out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        out_reward = pathlib.Path(args.out_reward)
        out_reward.parent.mkdir(parents=True, exist_ok=True)
        out_reward.write_text(f"{reward:.1f}\n", encoding="utf-8")
        print(
            f"[verifier] reward={reward:.1f} pass={passed}/{total} fail={failed} "
            f"elapsed={elapsed:.2f}s peak_rss={rss_kib/1024.0:.1f}MiB",
            file=sys.stderr,
        )

    # ------------------------------------------------------------------
    # Family 1: Integrity, Submission Boundary, Staging & Anti-Patching
    # ------------------------------------------------------------------
    integrity_ok = True
    for fname, expected_sha in FIXED_FILE_HASHES.items():
        fpath = ws / fname
        if not fpath.is_file():
            record_case("integrity_and_staging", f"fixed_{fname}", False, "file missing")
            integrity_ok = False
            continue
        data = fpath.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        ok = sha == expected_sha
        record_case(
            "integrity_and_staging",
            f"fixed_{fname}",
            ok,
            "ok" if ok else f"sha256 mismatch: {sha} != {expected_sha}",
        )
        if not ok:
            integrity_ok = False

    for fname, (pref_len, expected_sha) in EDITABLE_PREFIX_SPECS.items():
        fpath = ws / fname
        if not fpath.is_file():
            record_case("integrity_and_staging", f"prefix_{fname}", False, "file missing")
            integrity_ok = False
            continue
        data = fpath.read_bytes()
        if len(data) < pref_len or data[:pref_len][-len(EDIT_MARKER) :] != EDIT_MARKER:
            record_case(
                "integrity_and_staging",
                f"prefix_{fname}",
                False,
                "editable prefix or EDIT BELOW marker altered",
            )
            integrity_ok = False
            continue
        sha = hashlib.sha256(data[:pref_len]).hexdigest()
        ok = sha == expected_sha
        record_case(
            "integrity_and_staging",
            f"prefix_{fname}",
            ok,
            "ok" if ok else f"prefix sha256 mismatch: {sha} != {expected_sha}",
        )
        if not ok:
            integrity_ok = False

    if not integrity_ok:
        finalize({"aborted_at": "integrity_and_staging"})
        return

    # Stage ONLY the five contract modules into an isolated directory
    for fname in STAGED_FILES:
        shutil.copy2(ws / fname, staged_dir / fname)

    sys.path.insert(0, str(staged_dir))
    import_buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(import_buf):
            import utils as st_utils
            import cmap as st_cmap
            import trajectory as st_traj
            import cluster as st_cluster
            import pipeline as st_pipeline
    except Exception as exc:
        record_case(
            "integrity_and_staging",
            "module_import",
            False,
            f"import failed: {exc}",
        )
        finalize({"aborted_at": "module_import"})
        return

    import_stdout = import_buf.getvalue()
    record_case(
        "integrity_and_staging",
        "module_import_silent",
        len(import_stdout) == 0,
        "ok" if not import_stdout else f"import emitted stdout ({len(import_stdout)} chars)",
    )

    # Verify required classes/methods and anti-monkey-patching
    patch_issues = []
    for mod, name in [
        (st_utils, "utils"),
        (st_cmap, "cmap"),
        (st_traj, "trajectory"),
        (st_cluster, "cluster"),
        (st_pipeline, "pipeline"),
    ]:
        mod_file = pathlib.Path(mod.__file__).resolve()
        if mod_file.parent != staged_dir.resolve():
            patch_issues.append(f"{name} imported from unexpected location {mod_file}")
    if not hasattr(st_cluster.Clustering, "reduce"):
        patch_issues.append("Clustering.reduce missing")
    if not hasattr(st_traj.Trajectory, "profiles"):
        patch_issues.append("Trajectory.profiles missing")
    if st_pipeline.analyze.__module__ != "pipeline":
        patch_issues.append("pipeline.analyze was monkey-patched")
    if st_pipeline.fractions.__module__ != "pipeline":
        patch_issues.append("pipeline.fractions was monkey-patched")
    if st_utils.kabsch.__module__ != "utils":
        patch_issues.append("utils.kabsch was monkey-patched")
    if st_cmap.ContactMapFactory.mk_dmtx.__module__ != "cmap":
        patch_issues.append("ContactMapFactory.mk_dmtx was monkey-patched")
    if st_cmap.ContactMapFactory.mk_cmtx.__module__ != "cmap":
        patch_issues.append("ContactMapFactory.mk_cmtx was monkey-patched")
    if st_traj.Trajectory.superimpose_to.__module__ != "trajectory":
        patch_issues.append("Trajectory.superimpose_to was monkey-patched")
    if st_cluster.Clustering.representatives.__module__ != "cluster":
        patch_issues.append("Clustering.representatives was monkey-patched")

    record_case(
        "integrity_and_staging",
        "api_and_no_monkeypatch",
        len(patch_issues) == 0,
        "ok" if not patch_issues else "; ".join(patch_issues),
    )
    if patch_issues:
        finalize({"aborted_at": "api_and_no_monkeypatch"})
        return

    # ------------------------------------------------------------------
    # Family 2: Direct Trajectory.profiles Checks & Physical Invariants
    # ------------------------------------------------------------------
    for dcase in generate_direct_profile_cases():
        cname = dcase["name"]
        try:
            coords = dcase["coords"].copy()
            probs = dcase["probs"].copy()
            coords_b = coords.tobytes()
            probs_b = probs.tobytes()
            R, T, n_res, _ = coords.shape
            F = R * T
            B = probs.shape[0]
            traj = st_traj.Trajectory(st_traj.Atoms(coords[0, 0].copy()), coords, list(range(F)))
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                M, A, D = traj.profiles(probs)
            so = buf.getvalue()
            if so:
                raise RuntimeError(f"profiles emitted stdout ({len(so)} chars)")
            if coords.tobytes() != coords_b or probs.tobytes() != probs_b:
                raise RuntimeError("profiles mutated coordinates or probabilities")
            M = np.asarray(M)
            A = np.asarray(A)
            D = np.asarray(D)
            if M.shape != (B, n_res, 3) or A.shape != (B, n_res) or D.shape != (B, n_res, n_res):
                raise RuntimeError(f"wrong shapes: M={M.shape}, A={A.shape}, D={D.shape}")
            if not all(np.isrealobj(x) for x in (M,A,D)):
                raise RuntimeError("complex profiles")
            if not (np.all(np.isfinite(M)) and np.all(np.isfinite(A)) and np.all(np.isfinite(D))):
                raise RuntimeError("non-finite values in profiles")

            M_ref, A_ref, D_ref = ref_profiles(coords, probs)
            err_m = float(np.max(np.abs(M - M_ref)))
            err_a = float(np.max(np.abs(A - A_ref)))
            err_d = float(np.max(np.abs(D - D_ref)))
            if max(err_m, err_a, err_d) > 1e-7:
                raise RuntimeError(f"mismatch vs reference: M={err_m:.3e} A={err_a:.3e} D={err_d:.3e}")

            # Physical invariants: A >= 0, D symmetric & PSD, Cauchy-Schwarz A^2 <= diag(D)
            if np.any(A < -1e-12):
                raise RuntimeError(f"negative excursion min={float(A.min()):.3e}")
            for b in range(B):
                sym_err = float(np.max(np.abs(D[b] - D[b].T)))
                if sym_err > 1e-9:
                    raise RuntimeError(f"D not symmetric (err={sym_err:.3e})")
                min_eig = float(np.min(np.linalg.eigvalsh(0.5 * (D[b] + D[b].T))))
                if min_eig < -1e-8:
                    raise RuntimeError(f"D not PSD (min_eig={min_eig:.3e})")
                cs_viol = float(np.max(A[b] ** 2 - np.diag(D[b])))
                if cs_viol > 1e-9:
                    raise RuntimeError(f"Cauchy-Schwarz violated (max={cs_viol:.3e})")

            # Stationary residue exact zero checks
            for sidx in dcase.get("stationary_idx", []):
                if np.max(np.abs(A[:, sidx])) > 1e-10 or np.max(np.abs(D[:, sidx, :])) > 1e-10:
                    raise RuntimeError(f"stationary residue {sidx} has non-zero A/D")

            # Rigid translation invariance
            if "coords_unshifted" in dcase:
                c0 = dcase["coords_unshifted"].copy()
                t0 = st_traj.Trajectory(st_traj.Atoms(c0[0, 0].copy()), c0, list(range(F)))
                M0, A0, D0 = t0.profiles(probs.copy())
                t_err_m = float(np.max(np.abs((M - M0) - dcase["shift"][None, None, :])))
                t_err_a = float(np.max(np.abs(A - A0)))
                t_err_d = float(np.max(np.abs(D - D0)))
                if max(t_err_m, t_err_a, t_err_d) > 1e-7:
                    raise RuntimeError(
                        f"translation invariance violated: M={t_err_m:.3e} A={t_err_a:.3e} D={t_err_d:.3e}"
                    )

            # Rigid rotation invariance
            if "coords_unrotated" in dcase:
                c0 = dcase["coords_unrotated"].copy()
                t0 = st_traj.Trajectory(st_traj.Atoms(c0[0, 0].copy()), c0, list(range(F)))
                M0, A0, D0 = t0.profiles(probs.copy())
                r_err_m = float(np.max(np.abs(M - (M0 @ dcase["rot"]))))
                r_err_a = float(np.max(np.abs(A - A0)))
                r_err_d = float(np.max(np.abs(D - D0)))
                if max(r_err_m, r_err_a, r_err_d) > 1e-7:
                    raise RuntimeError(
                        f"rotation invariance violated: M={r_err_m:.3e} A={r_err_a:.3e} D={r_err_d:.3e}"
                    )

            record_case("direct_profiles", cname, True, f"max_err={max(err_m, err_a, err_d):.2e}")
        except Exception as exc:
            record_case("direct_profiles", cname, False, str(exc))

    # ------------------------------------------------------------------
    # Family 3: Interface Boundaries & Edge Cases
    # ------------------------------------------------------------------
    edge_cases = generate_interface_edge_cases()
    for ecase in edge_cases:
        cname = ecase["name"]
        try:
            out, so = run_analyze_checked(st_pipeline, ecase, check_immutability=True)
            ok, msg, rec = validate_and_reconstruct(ecase, out, so)
            if ok and cname == "edge_exact_cutoff_eq":
                # Explicitly check contact pair (0, 4) on frame 0 has distance == 6.0 -> contact 0.0
                if rec["contacts"][0, 0] != 0.0:
                    ok = False
                    msg = f"cutoff equality contact expected 0.0, got {rec['contacts'][0, 0]}"
            detail = (
                f"ok (rec_err={rec['max_rec_err']:.2e}, rep_err={rec['max_rep_err']:.2e})"
                if ok
                else msg
            )
            record_case("interface_and_boundaries", cname, ok, detail)
        except Exception as exc:
            record_case("interface_and_boundaries", cname, False, f"exception: {exc}")

    # ------------------------------------------------------------------
    # Family 4: Determinism, Statelessness & Anti-Bypass Verification
    # ------------------------------------------------------------------
    try:
        case_a = generate_scored_regime_case(0, 0)
        case_b = generate_scored_regime_case(3, 5)
        out_a1, so_a1 = run_analyze_checked(st_pipeline, case_a, check_immutability=True)
        out_b1, so_b1 = run_analyze_checked(st_pipeline, case_b, check_immutability=True)
        out_a2, so_a2 = run_analyze_checked(st_pipeline, case_a, check_immutability=True)
        if so_a1 or so_b1 or so_a2:
            raise RuntimeError("stdout emitted during determinism check")
        diff_a = float(np.max(np.abs(out_a1 - out_a2)))
        ok_det = diff_a <= 1e-12
        record_case(
            "determinism_and_antibypass",
            "determinism_after_unrelated",
            ok_det,
            f"max_abs_diff={diff_a:.3e}",
        )
    except Exception as exc:
        record_case("determinism_and_antibypass", "determinism_after_unrelated", False, str(exc))

    # Second determinism check on multi-replica high-S case
    try:
        case_c = generate_scored_regime_case(1, 11)
        case_d = generate_scored_regime_case(2, 19)
        out_c1, _ = run_analyze_checked(st_pipeline, case_c)
        _, _ = run_analyze_checked(st_pipeline, case_d)
        out_c2, _ = run_analyze_checked(st_pipeline, case_c)
        diff_c = float(np.max(np.abs(out_c1 - out_c2)))
        record_case(
            "determinism_and_antibypass",
            "determinism_multireplica_deep",
            diff_c <= 1e-12,
            f"max_abs_diff={diff_c:.3e}",
        )
    except Exception as exc:
        record_case("determinism_and_antibypass", "determinism_multireplica_deep", False, str(exc))

    # Anti-bypass upstream execution instrumentation check
    try:
        counts = {
            "kabsch": 0,
            "superimpose_to": 0,
            "mk_dmtx": 0,
            "mk_cmtx": 0,
            "representatives": 0,
            "reduce": 0,
            "fractions": 0,
            "profiles": 0,
        }
        orig_kabsch = st_utils.kabsch
        orig_super = st_traj.Trajectory.superimpose_to
        orig_dmtx = st_cmap.ContactMapFactory.mk_dmtx
        orig_cmtx = st_cmap.ContactMapFactory.mk_cmtx
        orig_reps = st_cluster.Clustering.representatives
        orig_reduce = st_cluster.Clustering.reduce
        orig_frac = st_pipeline.fractions
        orig_prof = st_traj.Trajectory.profiles

        def wrap_kabsch(*a, **kw):
            counts["kabsch"] += 1
            return orig_kabsch(*a, **kw)

        def wrap_super(self, *a, **kw):
            counts["superimpose_to"] += 1
            return orig_super(self, *a, **kw)

        def wrap_dmtx(self, *a, **kw):
            counts["mk_dmtx"] += 1
            return orig_dmtx(self, *a, **kw)

        def wrap_cmtx(self, *a, **kw):
            counts["mk_cmtx"] += 1
            return orig_cmtx(self, *a, **kw)

        def wrap_reps(self, *a, **kw):
            counts["representatives"] += 1
            return orig_reps(self, *a, **kw)

        def wrap_reduce(self, *a, **kw):
            counts["reduce"] += 1
            return orig_reduce(self, *a, **kw)

        def wrap_frac(*a, **kw):
            counts["fractions"] += 1
            return orig_frac(*a, **kw)

        def wrap_prof(self, *a, **kw):
            counts["profiles"] += 1
            return orig_prof(self, *a, **kw)

        try:
            st_utils.kabsch = wrap_kabsch
            st_traj.Trajectory.superimpose_to = wrap_super
            st_cmap.ContactMapFactory.mk_dmtx = wrap_dmtx
            st_cmap.ContactMapFactory.mk_cmtx = wrap_cmtx
            st_cluster.Clustering.representatives = wrap_reps
            st_cluster.Clustering.reduce = wrap_reduce
            st_pipeline.fractions = wrap_frac
            st_traj.Trajectory.profiles = wrap_prof

            probe = edge_cases[7]  # R=2, T=16, F=32
            out_p, so_p = run_analyze_checked(st_pipeline, probe)
            ok_p, msg_p, _ = validate_and_reconstruct(probe, out_p, so_p)
        finally:
            st_utils.kabsch = orig_kabsch
            st_traj.Trajectory.superimpose_to = orig_super
            st_cmap.ContactMapFactory.mk_dmtx = orig_dmtx
            st_cmap.ContactMapFactory.mk_cmtx = orig_cmtx
            st_cluster.Clustering.representatives = orig_reps
            st_cluster.Clustering.reduce = orig_reduce
            st_pipeline.fractions = orig_frac
            st_traj.Trajectory.profiles = orig_prof

        F_probe = probe["coordinates"].shape[0] * probe["coordinates"].shape[1]
        ab_ok = (
            ok_p
            and counts["kabsch"] >= F_probe
            and counts["superimpose_to"] >= 1
            and counts["mk_dmtx"] >= F_probe
            and counts["mk_cmtx"] >= F_probe
            and counts["representatives"] >= 1
            and counts["reduce"] >= 1
            and counts["fractions"] >= 1
            and counts["profiles"] >= 1
        )
        record_case(
            "determinism_and_antibypass",
            "upstream_execution_trace",
            ab_ok,
            f"counts={counts} valid={ok_p} ({msg_p})",
        )
    except Exception as exc:
        record_case("determinism_and_antibypass", "upstream_execution_trace", False, str(exc))

    # Rigid-motion consistency anti-bypass check
    try:
        base_case = generate_scored_regime_case(2, 7)
        rng_rot = np.random.default_rng(991122)
        rot_coords = base_case["coordinates"].copy()
        R, T, _, _ = rot_coords.shape
        for r in range(R):
            for t in range(T):
                rot_coords[r, t] = rot_coords[r, t] @ random_proper_rotation(rng_rot) + rng_rot.normal(
                    0.0, 100.0, size=3
                )
        rot_case = dict(base_case, coordinates=rot_coords)
        out_r, so_r = run_analyze_checked(st_pipeline, rot_case)
        ok_r, msg_r, rec_r = validate_and_reconstruct(rot_case, out_r, so_r)
        record_case(
            "determinism_and_antibypass",
            "rigid_motion_kabsch_consistency",
            ok_r,
            f"ok (rec_err={rec_r['max_rec_err']:.2e})" if ok_r else msg_r,
        )
    except Exception as exc:
        record_case(
            "determinism_and_antibypass",
            "rigid_motion_kabsch_consistency",
            False,
            str(exc),
        )

    # ------------------------------------------------------------------
    # Families 5..8: Scored regimes
    # ------------------------------------------------------------------
    outputs = hashlib.sha256()
    regime_metrics = {}
    all_axis_sq = {ax: [] for ax in AXES}

    for reg_spec in REGIME_SPECS:
        reg_id = reg_spec["id"]
        reg_name = reg_spec["name"]
        fam_name = f"regime_{reg_id}_{reg_name}"
        reg_sq = {ax: [] for ax in AXES}
        valid_count = 0
        first_failure = None

        for idx in range(CASES_PER_REGIME):
            scase = generate_scored_regime_case(reg_id, idx)
            try:
                out, so = run_analyze_checked(st_pipeline, scase, check_immutability=True)
                ok, msg, rec = validate_and_reconstruct(scase, out, so)
                if not ok:
                    if first_failure is None:
                        first_failure = f"{scase['name']}: {msg}"
                    continue
                errs = compute_trajectory_errors(
                    rec["aligned"], rec["contacts"], scase["base"], scase["bias"], rec
                )
                for ax in AXES:
                    reg_sq[ax].append(errs[ax])
                    all_axis_sq[ax].append(errs[ax])
                outputs.update(out.tobytes())
                valid_count += 1
            except Exception as exc:
                if first_failure is None:
                    first_failure = f"{scase['name']}: exception {exc}"

        record_case(
            fam_name,
            "all_valid_and_consistent",
            valid_count == CASES_PER_REGIME,
            f"{valid_count}/{CASES_PER_REGIME} valid"
            + (f"; first_fail={first_failure}" if first_failure else ""),
        )

        reg_scores = {}
        for ax in AXES:
            if valid_count == CASES_PER_REGIME:
                score = float(np.sqrt(np.mean(reg_sq[ax])))
                limit = REGIME_LIMITS[ax]
                passed_ax = score <= limit
                headroom_pct = 100.0 * (limit - score) / limit
                reg_scores[ax] = score
                record_case(
                    fam_name,
                    f"sla_{ax}",
                    passed_ax,
                    f"score={score:.6f} limit={limit:.7g} headroom={headroom_pct:+.2f}%",
                )
            else:
                reg_scores[ax] = None
                record_case(
                    fam_name,
                    f"sla_{ax}",
                    False,
                    f"incomplete regime ({valid_count}/{CASES_PER_REGIME})",
                )
        regime_metrics[fam_name] = reg_scores

    # ------------------------------------------------------------------
    # Family 9: Pooled Quantitative Acceptance & Resource Budget
    # ------------------------------------------------------------------
    pooled_scores = {}
    total_expected = len(REGIME_SPECS) * CASES_PER_REGIME
    for ax in AXES:
        if len(all_axis_sq[ax]) == total_expected:
            # Square root of mean of the 4 squared regime scores (identical to overall RMS)
            score = float(np.sqrt(np.mean(all_axis_sq[ax])))
            limit = POOLED_LIMITS[ax]
            passed_ax = score <= limit
            headroom_pct = 100.0 * (limit - score) / limit
            pooled_scores[ax] = score
            record_case(
                "pooled_and_resources",
                f"pooled_{ax}",
                passed_ax,
                f"score={score:.6f} limit={limit:.7g} headroom={headroom_pct:+.2f}%",
            )
        else:
            pooled_scores[ax] = None
            record_case(
                "pooled_and_resources",
                f"pooled_{ax}",
                False,
                f"incomplete trajectories ({len(all_axis_sq[ax])}/{total_expected})",
            )

    rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_ok = rss_kib <= MAX_RSS_KIB
    record_case(
        "pooled_and_resources",
        "peak_rss_under_3gib",
        rss_ok,
        f"peak_rss={rss_kib/1024.0:.2f}MiB limit=3072.00MiB",
    )

    finalize({"pooled": pooled_scores, "regimes": regime_metrics,
              "outputs_sha256": outputs.hexdigest()})


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)
