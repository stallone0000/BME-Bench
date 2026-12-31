"""Independent blind verifier for bme-219-physicsinmed-modeling-bilateral-ly.
Validates immutable core digests, anti-bypass hooks, exact Bayesian inference,
adversarial boundary cases, 6 hidden clinical/physical regimes x 40 phantoms,
and pooled/regime SLAs + resource budgets strictly per environment/CONTRACT.md.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import pathlib
import resource
import sys
import time
import traceback
from typing import Any

import numpy as np

from phantom_gen import (
    LIMITS_POOLED,
    LIMITS_REGIME,
    LOSS_NAMES,
    REGIME_SPECS,
    diag_feasible_summary,
    eval_case_losses,
    generate_boundary_cases,
    generate_evidence_unit_cases,
    generate_regime_phantom,
    q975_linear,
    ref_assess,
    ref_unilateral_evidence,
)

WORKSPACE = pathlib.Path("/workspace")
TESTS_DIR = pathlib.Path(__file__).resolve().parent
PROB_TOL = 2e-9
WEIGHT_TOL = 1e-7
DOSE_TOL = 1e-6
MAX_RSS_BYTES = 3 * 1024 * 1024 * 1024  # 3 GiB
MAX_WALL_SEC = 570.0
MAX_AVG_CORES = 2.35  # 2-CPU-thread budget with modest measurement margin


class Recorder:
    """Tracks per-case calls to Unilateral.evidence and Bilateral.posterior_state_dist."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.evidences: list[np.ndarray] = []
        self.evidence_errors: list[str] = []
        self.posteriors: list[np.ndarray] = []
        self.posterior_errors: list[str] = []
        self.bi_state_dist_calls: int = 0
        self.uni_state_dist_calls: int = 0


def _snapshot_case(case: dict) -> dict[str, Any]:
    snap: dict[str, Any] = {}
    for k, v in case.items():
        if isinstance(v, np.ndarray):
            snap[k] = (v.shape, v.dtype, v.tobytes())
        else:
            snap[k] = v
    return snap


def _check_unmutated(case: dict, snap: dict[str, Any]) -> str | None:
    if set(case.keys()) != set(snap.keys()):
        return "case dict keys mutated"
    for k, orig in snap.items():
        v = case[k]
        if isinstance(orig, tuple):
            if not isinstance(v, np.ndarray):
                return f"case[{k!r}] replaced with non-ndarray"
            if (v.shape, v.dtype, v.tobytes()) != orig:
                return f"case[{k!r}] array mutated"
        else:
            if v != orig:
                return f"case[{k!r}] scalar mutated"
    return None


def _check_immutable_files() -> list[tuple[str, bool, str]]:
    spec = json.loads((TESTS_DIR / "immutable.sha256").read_text())
    checks: list[tuple[str, bool, str]] = []

    for fname in ("graph.py", "modalities.py"):
        p = WORKSPACE / fname
        if not p.is_file():
            checks.append((f"digest_{fname}", False, f"missing {p}"))
            continue
        raw = p.read_bytes()
        h = hashlib.sha256(raw).hexdigest()
        ok = (len(raw) == spec[fname]["size"]) and (h == spec[fname]["sha256"])
        checks.append((f"digest_{fname}", ok, "ok" if ok else f"sha256 mismatch: {h}"))

    for fname in ("unilateral.py", "bilateral.py"):
        p = WORKSPACE / fname
        if not p.is_file():
            checks.append((f"digest_{fname}_prefix", False, f"missing {p}"))
            continue
        raw = p.read_bytes()
        marker = spec[fname]["marker"].encode("utf-8")
        idx = raw.find(marker)
        if idx != spec[fname]["prefix_len"]:
            checks.append((f"digest_{fname}_prefix", False, f"immutable prefix length mismatch ({idx} != {spec[fname]['prefix_len']})"))
            continue
        h = hashlib.sha256(raw[:idx]).hexdigest()
        ok = h == spec[fname]["prefix_sha256"]
        checks.append((f"digest_{fname}_prefix", ok, "ok" if ok else f"prefix sha256 mismatch: {h}"))

    return checks


def _validate_imported_modules():
    if str(WORKSPACE) in sys.path:
        sys.path.remove(str(WORKSPACE))
    sys.path.insert(0, str(WORKSPACE))

    import graph
    import modalities
    import unilateral
    import bilateral

    checks: list[tuple[str, bool, str]] = []
    for name, mod in (("graph", graph), ("modalities", modalities), ("unilateral", unilateral), ("bilateral", bilateral)):
        mod_file = getattr(mod, "__file__", None)
        ok = mod_file is not None and pathlib.Path(mod_file).resolve() == (WORKSPACE / f"{name}.py").resolve()
        checks.append((f"module_path_{name}", ok, "ok" if ok else f"shadowed module: {mod_file}"))

    # Verify core immutable methods were not rebound or monkey-patched
    expected_classes = (
        ("Unilateral_class", hasattr(unilateral, "Unilateral") and isinstance(unilateral.Unilateral, type)),
        ("Bilateral_class", hasattr(bilateral, "Bilateral") and isinstance(bilateral.Bilateral, type)),
        ("Unilateral_state_dist_fn", callable(getattr(unilateral.Unilateral, "state_dist", None))),
        ("Bilateral_state_dist_fn", callable(getattr(bilateral.Bilateral, "state_dist", None))),
        ("Bilateral_posterior_fn", callable(getattr(bilateral.Bilateral, "posterior_state_dist", None))),
        ("Bilateral_assess_fn", callable(getattr(bilateral.Bilateral, "assess", None))),
        ("Bilateral_plan_fn", callable(getattr(bilateral.Bilateral, "plan", None))),
        ("Representation_unpatched", getattr(unilateral, "Representation", None) is graph.Representation),
        ("Modality_unpatched", getattr(unilateral, "Modality", None) is modalities.Modality),
        ("Unilateral_unpatched", getattr(bilateral, "Unilateral", None) is unilateral.Unilateral),
    )
    for cname, ok in expected_classes:
        checks.append((cname, ok, "ok" if ok else "missing or rebound core symbol"))

    # Verify code objects of immutable methods match unmodified source bytes
    try:
        u_src = (WORKSPACE / "unilateral.py").read_bytes()
        u_prefix = u_src[: u_src.index(b"    def evidence(")].decode("utf-8") + "    pass\n"
        u_ns: dict[str, Any] = {}
        exec(compile(u_prefix, str(WORKSPACE / "unilateral.py"), "exec"), u_ns)
        u_orig_code = u_ns["Unilateral"].state_dist.__code__
        u_live_code = unilateral.Unilateral.state_dist.__code__
        ok_u = (u_orig_code.co_code == u_live_code.co_code) and (u_orig_code.co_names == u_live_code.co_names)
        checks.append(("unilateral_state_dist_bytecode", ok_u, "ok" if ok_u else "Unilateral.state_dist rebound/patched"))

        b_src = (WORKSPACE / "bilateral.py").read_bytes()
        b_prefix = b_src[: b_src.index(b"    @staticmethod")].decode("utf-8") + "    pass\n"
        b_ns: dict[str, Any] = {}
        exec(compile(b_prefix, str(WORKSPACE / "bilateral.py"), "exec"), b_ns)
        for meth in ("__init__", "state_dist", "posterior_state_dist"):
            oc = getattr(b_ns["Bilateral"], meth).__code__
            lc = getattr(bilateral.Bilateral, meth).__code__
            ok_m = (oc.co_code == lc.co_code) and (oc.co_names == lc.co_names)
            checks.append((f"bilateral_{meth}_bytecode", ok_m, "ok" if ok_m else f"Bilateral.{meth} rebound/patched"))
    except Exception as exc:
        checks.append(("bytecode_verification", False, f"exception: {exc}"))

    return graph, modalities, unilateral, bilateral, checks


def _install_hooks(unilateral, bilateral) -> Recorder:
    rec = Recorder()
    orig_evidence = unilateral.Unilateral.evidence
    orig_uni_sd = unilateral.Unilateral.state_dist
    orig_bi_sd = bilateral.Bilateral.state_dist
    orig_post = bilateral.Bilateral.posterior_state_dist

    def wrapped_evidence(self, findings, calibration):
        f_arr = np.asarray(findings)
        c_arr = np.asarray(calibration)
        if f_arr.shape != (2, 4):
            rec.evidence_errors.append(f"evidence findings shape {f_arr.shape} != (2, 4)")
        if c_arr.shape != (2, 4, 2):
            rec.evidence_errors.append(f"evidence calibration shape {c_arr.shape} != (2, 4, 2)")
        out = orig_evidence(self, findings, calibration)
        if not isinstance(out, np.ndarray) or out.dtype != np.float64 or out.shape != (16,) or not np.all(np.isfinite(out)):
            rec.evidence_errors.append(
                f"evidence invalid return: type={type(out).__name__}, dtype={getattr(out, 'dtype', None)}, shape={getattr(out, 'shape', None)}"
            )
        else:
            rec.evidences.append(out.copy())
        return out

    def wrapped_uni_sd(self):
        rec.uni_state_dist_calls += 1
        return orig_uni_sd(self)

    def wrapped_bi_sd(self):
        rec.bi_state_dist_calls += 1
        return orig_bi_sd(self)

    def wrapped_post(self, diagnosis_given_state):
        if not isinstance(diagnosis_given_state, dict) or set(diagnosis_given_state.keys()) != {"ipsi", "contra"}:
            rec.posterior_errors.append(f"posterior_state_dist arg invalid keys: {type(diagnosis_given_state)}")
        else:
            for side in ("ipsi", "contra"):
                vec = diagnosis_given_state[side]
                if not isinstance(vec, np.ndarray) or vec.shape != (16,) or vec.dtype != np.float64 or not np.all(np.isfinite(vec)):
                    rec.posterior_errors.append(f"posterior_state_dist[{side!r}] invalid array")
                else:
                    if not any(float(np.max(np.abs(vec - ev))) <= 1e-12 for ev in rec.evidences):
                        rec.posterior_errors.append(f"posterior_state_dist[{side!r}] did not come from Unilateral.evidence")
        out = orig_post(self, diagnosis_given_state)
        if isinstance(out, np.ndarray):
            rec.posteriors.append(out.copy())
        else:
            rec.posterior_errors.append(f"posterior_state_dist returned non-ndarray: {type(out)}")
        return out

    unilateral.Unilateral.evidence = wrapped_evidence
    unilateral.Unilateral.state_dist = wrapped_uni_sd
    bilateral.Bilateral.state_dist = wrapped_bi_sd
    bilateral.Bilateral.posterior_state_dist = wrapped_post
    return rec


def _evaluate_single_case(
    bilateral_cls,
    rec: Recorder,
    case: dict,
    reserve=None, check_mut: bool = True,
) -> tuple[bool, str, dict[str, Any]]:
    D = int(case["theta"].shape[0])
    B = int(case["bath"].shape[0])
    post_ref, miss_ref = ref_assess(case)
    pos_mask, _feas, K, q_ref = diag_feasible_summary(case["scans"], miss_ref, case["tau"])

    snap = _snapshot_case(case) if check_mut else None
    rec.reset()
    stdout_buf = io.StringIO()

    try:
        with contextlib.redirect_stdout(stdout_buf):
            assess_ret = bilateral_cls.assess(case)
    except Exception as exc:
        return False, f"assess raised {type(exc).__name__}: {exc}", {}

    if stdout_buf.getvalue():
        return False, f"assess printed to stdout ({len(stdout_buf.getvalue())} chars)", {}

    if check_mut and snap is not None:
        m_err = _check_unmutated(case, snap)
        if m_err is not None:
            return False, f"assess mutated input: {m_err}", {}

    if not isinstance(assess_ret, (tuple, list)) or len(assess_ret) != 2:
        return False, f"assess must return 2-tuple, got {type(assess_ret).__name__}", {}
    posterior, miss = assess_ret

    if not isinstance(posterior, np.ndarray) or posterior.dtype != np.float64 or posterior.shape != (D, 16, 16):
        return False, f"posterior invalid type/dtype/shape: {type(posterior).__name__}/{getattr(posterior, 'dtype', None)}/{getattr(posterior, 'shape', None)}", {}
    if not np.all(np.isfinite(posterior)):
        return False, "posterior contains non-finite values", {}

    if not isinstance(miss, np.ndarray) or miss.dtype != np.float64 or miss.shape != (D, 256):
        return False, f"miss invalid type/dtype/shape: {type(miss).__name__}/{getattr(miss, 'dtype', None)}/{getattr(miss, 'shape', None)}", {}
    if not np.all(np.isfinite(miss)):
        return False, "miss contains non-finite values", {}

    # Anti-bypass hook checks
    if rec.evidence_errors:
        return False, f"evidence hook error: {rec.evidence_errors[0]}", {}
    if rec.posterior_errors:
        return False, f"posterior_state_dist hook error: {rec.posterior_errors[0]}", {}
    if len(rec.evidences) < 2 * D:
        return False, f"Unilateral.evidence called {len(rec.evidences)} < {2 * D} times", {}
    if len(rec.posteriors) != D:
        return False, f"Bilateral.posterior_state_dist called {len(rec.posteriors)} != {D} times", {}
    if rec.bi_state_dist_calls < D or rec.uni_state_dist_calls < 2 * D:
        return False, f"state_dist bypass detected (bi={rec.bi_state_dist_calls}, uni={rec.uni_state_dist_calls})", {}

    rec_post_stack = np.stack(rec.posteriors, axis=0)
    if rec_post_stack.shape != (D, 16, 16):
        return False, f"recorded posteriors shape {rec_post_stack.shape} != {(D, 16, 16)}", {}
    rec_diff = float(np.max(np.abs(rec_post_stack - posterior)))
    if rec_diff > PROB_TOL:
        return False, f"returned posterior diverges from recorded posterior_state_dist by {rec_diff:.3e} > {PROB_TOL}", {}

    post_err = float(np.max(np.abs(posterior - post_ref)))
    if post_err > PROB_TOL:
        return False, f"posterior max abs error {post_err:.3e} > {PROB_TOL}", {}

    miss_err = float(np.max(np.abs(miss - miss_ref)))
    if miss_err > PROB_TOL:
        return False, f"miss max abs error {miss_err:.3e} > {PROB_TOL}", {}

    # Plan evaluation
    post_bytes = posterior.tobytes() if check_mut else None
    miss_bytes = miss.tobytes() if check_mut else None
    stdout_buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(stdout_buf):
            plan_ret = bilateral_cls.plan(case, posterior, miss)
    except Exception as exc:
        return False, f"plan raised {type(exc).__name__}: {exc}", {}

    if stdout_buf.getvalue():
        return False, f"plan printed to stdout ({len(stdout_buf.getvalue())} chars)", {}

    if check_mut and snap is not None:
        m_err = _check_unmutated(case, snap)
        if m_err is not None:
            return False, f"plan mutated case input: {m_err}", {}
        if posterior.tobytes() != post_bytes or miss.tobytes() != miss_bytes:
            return False, "plan mutated posterior or miss input", {}

    if not isinstance(plan_ret, (tuple, list)) or len(plan_ret) != 2:
        return False, f"plan must return 2-tuple, got {type(plan_ret).__name__}", {}
    field_raw, weights = plan_ret

    if isinstance(field_raw, (bool, np.bool_)) or not isinstance(field_raw, (int, np.integer)):
        return False, f"field must be int/np.integer (not bool), got {type(field_raw).__name__}", {}
    field = int(field_raw)
    if not (0 <= field <= 255):
        return False, f"field {field} out of range 0..255", {}

    if not isinstance(weights, np.ndarray) or weights.dtype != np.float64 or weights.shape != (B,):
        return False, f"weights invalid type/dtype/shape: {type(weights).__name__}/{getattr(weights, 'dtype', None)}/{getattr(weights, 'shape', None)}", {}
    if not np.all(np.isfinite(weights)):
        return False, "weights contain non-finite values", {}

    # Diagnostic safety checks (independent reference probabilities, no risk tolerance!)
    if (field & pos_mask) != pos_mask:
        return False, f"field {field:#04x} omits positive scan levels (pos_mask={pos_mask:#04x})", {}
    q_sel = float(q_ref[field])
    if not (q_sel < float(case["tau"])):
        return False, f"field {field} violates credible miss bound: q975={q_sel:.12g} >= tau={case['tau']:.12g}", {}

    # Weight bounds (1e-7 tolerance)
    w_min = float(np.min(weights))
    w_max = float(np.max(weights))
    if w_min < -WEIGHT_TOL or w_max > 1.5 + WEIGHT_TOL:
        return False, f"weights out of [0, 1.5]: min={w_min:.3e}, max={w_max:.6f}", {}

    # Dose limits across all 3 setups (1e-6 tolerance)
    target_d = np.einsum("snb,b->sn", case["target"], weights)
    t_max = float(np.max(target_d))
    if t_max > 1.32 + DOSE_TOL:
        return False, f"target hotspot {t_max:.6f} > 1.32", {}
    for l in range(8):
        if (field >> (7 - l)) & 1:
            t_min = float(np.min(target_d[:, 3 * l:3 * l + 3]))
            if t_min < 1.0 - DOSE_TOL:
                return False, f"included level {l} underdosed: min={t_min:.6f} < 1.0", {}

    organ_d = np.einsum("sgkb,b->sgk", case["organ"], weights)
    o_max = float(np.max(organ_d))
    if o_max > 0.95 + DOSE_TOL:
        return False, f"organ subregion dose {o_max:.6f} > 0.95", {}

    cord_d = np.einsum("scb,b->sc", case["cord"], weights)
    c_max = float(np.max(cord_d))
    if c_max > 0.65 + DOSE_TOL:
        return False, f"cord dose {c_max:.6f} > 0.65", {}

    # Protect the same tissue in all three setups.
    hot = (organ_d.max(axis=0) > case["volume"] + DOSE_TOL).sum(axis=1)
    if hot.max() > 4:
        return False, f"volume exceeded: {hot.tolist()}", {}
    if reserve is None:
        reserve = np.ones((3,12))
    losses = eval_case_losses(case, miss_ref, K, field, weights, reserve)
    info = {
        "field": field, "weights": weights.copy(),
        "volume_active": bool(np.any(np.abs(organ_d.max(axis=0) - case["volume"]) <= 1e-6)),
        "omitted_dose": bool(any(np.min(target_d[:,3*i:3*i+3]) > .1 for i in range(8) if not field & (128 >> i))),
        "K": K,
        "losses": losses,
        "posterior": posterior,
        "miss": miss,
        "post_err": post_err,
        "miss_err": miss_err,
    }
    return True, "ok", info


def main() -> int:
    out_json = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path("/logs/verifier/results.json")
    out_reward = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else pathlib.Path("/logs/verifier/reward.txt")

    t_start = time.monotonic()
    rusage_start = resource.getrusage(resource.RUSAGE_SELF)

    fingerprint = hashlib.sha256()
    families: dict[str, dict[str, Any]] = {}
    cases_log: list[dict[str, Any]] = []

    def record_case(family: str, case_id: str, passed: bool, detail: str = "") -> None:
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1
        entry = {"family": family, "id": case_id, "status": "pass" if passed else "fail"}
        if detail and detail != "ok":
            entry["detail"] = detail
        cases_log.append(entry)

    # ------------------------------------------------------------------
    # Family 1: Integrity, immutable digests, module authenticity & Unilateral.evidence
    # ------------------------------------------------------------------
    fam_int = "integrity_antibypass"
    digest_checks = _check_immutable_files()
    all_digests_ok = True
    for cname, ok, detail in digest_checks:
        record_case(fam_int, cname, ok, detail)
        if not ok:
            all_digests_ok = False

    imported_ok = False
    unilateral = None
    bilateral = None
    try:
        _g, _m, unilateral, bilateral, mod_checks = _validate_imported_modules()
        imported_ok = True
        for cname, ok, detail in mod_checks:
            record_case(fam_int, cname, ok, detail)
            if not ok:
                imported_ok = False
    except Exception as exc:
        record_case(fam_int, "import_workspace_modules", False, f"{type(exc).__name__}: {exc}")

    if imported_ok and unilateral is not None and bilateral is not None:
        # Direct unit tests of Unilateral.evidence before wrapping
        for ename, th_side, findings, cal_side in generate_evidence_unit_cases():
            f_bytes = findings.tobytes()
            c_bytes = cal_side.tobytes()
            stdout_buf = io.StringIO()
            try:
                u_obj = unilateral.Unilateral(th_side)
                with contextlib.redirect_stdout(stdout_buf):
                    got = u_obj.evidence(findings, cal_side)
                ref = ref_unilateral_evidence(findings, cal_side)
                if stdout_buf.getvalue():
                    record_case(fam_int, ename, False, "evidence printed to stdout")
                elif findings.tobytes() != f_bytes or cal_side.tobytes() != c_bytes:
                    record_case(fam_int, ename, False, "evidence mutated inputs")
                elif not isinstance(got, np.ndarray) or got.dtype != np.float64 or got.shape != (16,) or not np.all(np.isfinite(got)):
                    record_case(fam_int, ename, False, f"invalid output type/dtype/shape: {type(got).__name__}/{getattr(got, 'dtype', None)}/{getattr(got, 'shape', None)}")
                else:
                    err = float(np.max(np.abs(got - ref)))
                    record_case(fam_int, ename, err <= PROB_TOL, "ok" if err <= PROB_TOL else f"max abs err {err:.3e} > {PROB_TOL}")
            except Exception as exc:
                record_case(fam_int, ename, False, f"raised {type(exc).__name__}: {exc}")

        # Install anti-bypass instrumentation
        rec = _install_hooks(unilateral, bilateral)

        # ------------------------------------------------------------------
        # Family 2: Boundary, edge-dimension, numerical stability & statelessness
        # ------------------------------------------------------------------
        fam_bnd = "prob_boundary_invariance"
        boundary_cases = generate_boundary_cases()
        probe_first_post = None
        probe_first_miss = None
        probe_case = None

        for idx_b, (bname, bcase) in enumerate(boundary_cases):
            ok, detail, info = _evaluate_single_case(bilateral.Bilateral, rec, bcase, check_mut=True)
            record_case(fam_bnd, bname, ok, detail)
            if idx_b == 0 and ok:
                probe_first_post = info["posterior"].copy()
                probe_first_miss = info["miss"].copy()
                probe_case = bcase

        # Re-run first boundary case after all intervening boundary cases to check statelessness
        if probe_case is not None and probe_first_post is not None and probe_first_miss is not None:
            ok2, detail2, info2 = _evaluate_single_case(bilateral.Bilateral, rec, probe_case, check_mut=True)
            if not ok2:
                record_case(fam_bnd, "B12_stateless_reprobe", False, detail2)
            else:
                dp = float(np.max(np.abs(info2["posterior"] - probe_first_post)))
                dm = float(np.max(np.abs(info2["miss"] - probe_first_miss)))
                ok_st = (dp <= 1e-12) and (dm <= 1e-12)
                record_case(fam_bnd, "B12_stateless_reprobe", ok_st, "ok" if ok_st else f"stateful drift: dp={dp:.3e}, dm={dm:.3e}")
        else:
            record_case(fam_bnd, "B12_stateless_reprobe", False, "skipped because B01 failed")

        # ------------------------------------------------------------------
        # Families 3..8: 6 Hidden Regimes x 40 Independent Phantoms = 240 Phantoms
        # ------------------------------------------------------------------
        regime_means_list: list[np.ndarray] = []
        all_regimes_complete = True

        for r_idx, spec in enumerate(REGIME_SPECS):
            rname = spec[0]
            rng = np.random.default_rng(613859 + spec[1])
            regime_losses: list[np.ndarray] = []
            regime_cases_ok = True
            active = incidental = 0

            for c_idx in range(40):
                phantom, reserve = generate_regime_phantom(rng, spec, c_idx)
                ok, detail, info = _evaluate_single_case(
                    bilateral.Bilateral, rec, phantom, reserve
                )
                record_case(rname, f"r{r_idx + 1:02d}_c{c_idx + 1:02d}", ok, detail)
                if ok:
                    active += info["volume_active"]
                    incidental += info["omitted_dose"]
                    fingerprint.update(bytes([info["field"]]))
                    for key in ("posterior", "miss", "weights", "losses"):
                        fingerprint.update(info[key].tobytes())
                    regime_losses.append(info["losses"])
                else:
                    regime_cases_ok = False
                    all_regimes_complete = False

            if regime_cases_ok and len(regime_losses) == 40:
                rmean = np.mean(np.stack(regime_losses, axis=0), axis=0)
                regime_means_list.append(rmean)
                families[rname].update(volume_active=active, omitted_dose=incidental)
                families[rname]["means"] = {LOSS_NAMES[i]: float(rmean[i]) for i in range(5)}
                for i in range(5):
                    ok_lim = float(rmean[i]) <= float(LIMITS_REGIME[i])
                    record_case(
                        rname,
                        f"r{r_idx + 1:02d}_sla_{LOSS_NAMES[i]}",
                        ok_lim,
                        "ok" if ok_lim else f"mean={rmean[i]:.8f} > limit={LIMITS_REGIME[i]:.6f}",
                    )
            else:
                for i in range(5):
                    record_case(rname, f"r{r_idx + 1:02d}_sla_{LOSS_NAMES[i]}", False, "incomplete regime due to case failures")

        # ------------------------------------------------------------------
        # Family 9: Pooled 6-Regime SLA + Memory/Time/CPU Resource Budget
        # ------------------------------------------------------------------
        fam_pool = "pooled_sla_and_resources"
        if all_regimes_complete and len(regime_means_list) == len(REGIME_SPECS):
            pooled = np.mean(np.stack(regime_means_list, axis=0), axis=0)
            families.setdefault(fam_pool, {"total": 0, "pass": 0, "fail": 0})
            families[fam_pool]["pooled"] = {LOSS_NAMES[i]: float(pooled[i]) for i in range(5)}
            families[fam_pool]["pooled_limits"] = {LOSS_NAMES[i]: float(LIMITS_POOLED[i]) for i in range(5)}
            families[fam_pool]["pooled_headroom_pct"] = {
                LOSS_NAMES[i]: round(100.0 * (1.0 - float(pooled[i]) / float(LIMITS_POOLED[i])), 2)
                for i in range(5)
            }
            for i in range(5):
                ok_p = float(pooled[i]) <= float(LIMITS_POOLED[i])
                record_case(
                    fam_pool,
                    f"pooled_sla_{LOSS_NAMES[i]}",
                    ok_p,
                    "ok" if ok_p else f"pooled={pooled[i]:.8f} > limit={LIMITS_POOLED[i]:.6f}",
                )
        else:
            for i in range(5):
                record_case(fam_pool, f"pooled_sla_{LOSS_NAMES[i]}", False, "incomplete regimes")

        wall_sec = time.monotonic() - t_start
        rusage_end = resource.getrusage(resource.RUSAGE_SELF)
        # Linux ru_maxrss is in KiB
        rss_bytes = int(rusage_end.ru_maxrss) * 1024
        cpu_sec = (rusage_end.ru_utime - rusage_start.ru_utime) + (rusage_end.ru_stime - rusage_start.ru_stime)
        avg_cores = cpu_sec / max(wall_sec, 1e-3)

        families.setdefault(fam_pool, {"total": 0, "pass": 0, "fail": 0})
        families[fam_pool]["metrics"] = {
            "wall_sec": round(wall_sec, 3),
            "cpu_sec": round(cpu_sec, 3),
            "avg_cores": round(avg_cores, 3),
            "peak_rss_mib": round(rss_bytes / (1024 * 1024), 2),
        }
        record_case(fam_pool, "budget_wall_time", wall_sec <= MAX_WALL_SEC,
                    "ok" if wall_sec <= MAX_WALL_SEC else f"wall_sec={wall_sec:.2f} > {MAX_WALL_SEC}")
        record_case(fam_pool, "budget_memory_3gib", rss_bytes <= MAX_RSS_BYTES,
                    "ok" if rss_bytes <= MAX_RSS_BYTES else f"rss={rss_bytes / (1024**3):.3f} GiB > 3.0 GiB")
        record_case(fam_pool, "budget_cpu_threads", avg_cores <= MAX_AVG_CORES,
                    "ok" if avg_cores <= MAX_AVG_CORES else f"avg_cores={avg_cores:.2f} > {MAX_AVG_CORES}")

    total = sum(f["total"] for f in families.values())
    passed = sum(f["pass"] for f in families.values())
    failed = sum(f["fail"] for f in families.values())

    # Require all expected checks to have run (320 checks when fully executed)
    reward = 1.0 if (total == 320 and failed == 0 and passed == total and all_digests_ok and imported_ok) else 0.0

    # Keep results.json compact: include all failures + summary of passing cases
    # Wait: contract expects {"counts": {"total": N, "pass": P, "fail": F}, "families": {...}, "cases": [...]}
    result = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "families": families,
        "cases": cases_log,
        "output_sha256": fingerprint.hexdigest(),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2) + "\n")
    out_reward.write_text(f"{reward:.1f}\n")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:
        out_json = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path("/logs/verifier/results.json")
        out_reward = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else pathlib.Path("/logs/verifier/reward.txt")
        out_json.parent.mkdir(parents=True, exist_ok=True)
        tb = traceback.format_exc()
        fallback = {
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "families": {"verifier_runtime": {"total": 1, "pass": 0, "fail": 1}},
            "cases": [{"family": "verifier_runtime", "id": "uncaught_exception", "status": "fail", "detail": tb[-1000:]}],
        }
        out_json.write_text(json.dumps(fallback, indent=2) + "\n")
        out_reward.write_text("0.0\n")
        raise SystemExit(0)
