"""Blind independent verifier for bme-219-physicsinmed-modeling-bilateral-ly."""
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

import numpy as np

from phantom_gen import (
    REGIME_NAMES,
    eligible_masks_info,
    generate_all_scored_regimes,
    generate_boundary_cases,
    generate_direct_evidence_cases,
    linear_percentile_975,
    marginal_involvement,
    ref_assess,
    ref_unilateral_evidence,
)

WORKSPACE = pathlib.Path("/workspace")
TESTS_DIR = pathlib.Path(__file__).resolve().parent
LOG_DIR = pathlib.Path("/logs/verifier")

POOLED_LIMITS = {
    "ipsi_salivary": 0.0145,
    "contra_salivary": 0.0145,
    "swallowing": 0.0145,
    "bath": 1.535,
    "residual": 0.526,
}
REGIME_LIMITS = {
    "ipsi_salivary": 0.0148,
    "contra_salivary": 0.0148,
    "swallowing": 0.0148,
    "bath": 1.565,
    "residual": 0.548,
}
METRIC_KEYS = ("ipsi_salivary", "contra_salivary", "swallowing", "bath", "residual")

MAX_RSS_KIB = 3 * 1024 * 1024  # 3 GiB
MAX_CPU_RATIO = 2.35


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _snapshot_obj(obj) -> dict:
    snap = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, np.ndarray):
                snap[k] = (v.shape, str(v.dtype), _sha256_bytes(np.ascontiguousarray(v).tobytes()))
            else:
                snap[k] = (type(v).__name__, repr(v))
    elif isinstance(obj, np.ndarray):
        snap["arr"] = (obj.shape, str(obj.dtype), _sha256_bytes(np.ascontiguousarray(obj).tobytes()))
    return snap


def _code_sig(fn) -> tuple:
    code = fn.__code__
    return (code.co_code, code.co_names, code.co_varnames, code.co_argcount, code.co_kwonlyargcount)


def _check_integrity_and_import() -> tuple[bool, list[str], dict]:
    errors: list[str] = []
    sha_file = TESTS_DIR / "immutable.sha256"
    lines = [ln.strip() for ln in sha_file.read_text().splitlines() if ln.strip()]
    expected_prefixes: dict[str, bytes] = {}

    for ln in lines:
        exp_hex, spec = ln.split(None, 1)
        if ":prefix:" in spec:
            fname, _, n_str = spec.partition(":prefix:")
            n_bytes = int(n_str)
            p = WORKSPACE / fname
            if not p.is_file():
                errors.append(f"Missing required file: {p}")
                continue
            raw = p.read_bytes()
            if len(raw) < n_bytes:
                errors.append(f"{fname} shorter than immutable prefix ({len(raw)} < {n_bytes})")
                continue
            got_hex = _sha256_bytes(raw[:n_bytes])
            if got_hex != exp_hex:
                errors.append(f"{fname} immutable prefix digest mismatch: got {got_hex}, expected {exp_hex}")
            else:
                expected_prefixes[fname] = raw[:n_bytes]
        else:
            p = WORKSPACE / spec
            if not p.is_file():
                errors.append(f"Missing required file: {p}")
                continue
            got_hex = _sha256_bytes(p.read_bytes())
            if got_hex != exp_hex:
                errors.append(f"{spec} digest mismatch: got {got_hex}, expected {exp_hex}")

    if errors:
        return False, errors, {}

    # Import workspace modules cleanly without stdout pollution
    if str(WORKSPACE) not in sys.path:
        sys.path.insert(0, str(WORKSPACE))

    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            import graph as mod_graph
            import modalities as mod_modalities
            import unilateral as mod_unilateral
            import bilateral as mod_bilateral
    except Exception as exc:
        errors.append(f"Import error: {exc}\n{traceback.format_exc()}")
        return False, errors, {}

    if buf.getvalue():
        errors.append(f"Unexpected stdout during import: {buf.getvalue()[:200]!r}")

    # Verify module file origins (no shadow modules)
    for mod_name, mod in (
        ("graph", mod_graph),
        ("modalities", mod_modalities),
        ("unilateral", mod_unilateral),
        ("bilateral", mod_bilateral),
    ):
        mfile = getattr(mod, "__file__", None)
        exp_path = os.path.realpath(str(WORKSPACE / f"{mod_name}.py"))
        if mfile is None or os.path.realpath(mfile) != exp_path:
            errors.append(f"Module {mod_name} origin mismatch: got {mfile!r}, expected {exp_path!r}")

    # Verify unmodified bytecode of immutable methods against compiled prefix
    try:
        u_src = expected_prefixes["unilateral.py"].decode("utf-8") + "    def evidence(self, findings, calibration):\n        pass\n"
        b_src = expected_prefixes["bilateral.py"].decode("utf-8") + "    @staticmethod\n    def assess(case):\n        pass\n"
        u_ns: dict = {}
        b_ns: dict = {}
        exec(compile(u_src, "<ref_unilateral>", "exec"), u_ns)
        exec(compile(b_src, "<ref_bilateral>", "exec"), b_ns)
        RefU = u_ns["Unilateral"]
        RefB = b_ns["Bilateral"]

        U = getattr(mod_unilateral, "Unilateral", None)
        B = getattr(mod_bilateral, "Bilateral", None)
        if U is None or B is None:
            errors.append("Missing Unilateral or Bilateral class")
            return False, errors, {}

        if getattr(U, "__module__", None) != "unilateral":
            errors.append(f"Unilateral.__module__ is {U.__module__!r}, expected 'unilateral'")
        if getattr(B, "__module__", None) != "bilateral":
            errors.append(f"Bilateral.__module__ is {B.__module__!r}, expected 'bilateral'")
        if getattr(mod_bilateral, "Unilateral", None) is not U:
            errors.append("bilateral.Unilateral was rebound")

        for mname in ("__init__", "state_dist"):
            fn = getattr(U, mname, None)
            ref_fn = getattr(RefU, mname)
            if fn is None or not hasattr(fn, "__code__") or _code_sig(fn) != _code_sig(ref_fn):
                errors.append(f"Unilateral.{mname} bytecode/identity modified or rebound")

        for mname in ("__init__", "state_dist", "posterior_state_dist"):
            fn = getattr(B, mname, None)
            ref_fn = getattr(RefB, mname)
            if fn is None or not hasattr(fn, "__code__") or _code_sig(fn) != _code_sig(ref_fn):
                errors.append(f"Bilateral.{mname} bytecode/identity modified or rebound")

        if not hasattr(U, "evidence") or not callable(U.evidence):
            errors.append("Unilateral.evidence missing or not callable")
        if not hasattr(B, "assess") or not callable(B.assess):
            errors.append("Bilateral.assess missing or not callable")
        if not hasattr(B, "plan") or not callable(B.plan):
            errors.append("Bilateral.plan missing or not callable")
    except Exception as exc:
        errors.append(f"Bytecode integrity check error: {exc}")

    mods = {
        "graph": mod_graph,
        "modalities": mod_modalities,
        "unilateral": mod_unilateral,
        "bilateral": mod_bilateral,
        "Unilateral": getattr(mod_unilateral, "Unilateral", None),
        "Bilateral": getattr(mod_bilateral, "Bilateral", None),
    }
    return len(errors) == 0, errors, mods


class CallAuditor:
    """Intercepts live calls to Unilateral/Bilateral methods without altering behavior."""

    def __init__(self, Unilateral, Bilateral):
        self.Unilateral = Unilateral
        self.Bilateral = Bilateral
        self.orig_u_ev = Unilateral.evidence
        self.orig_u_sd = Unilateral.state_dist
        self.orig_b_sd = Bilateral.state_dist
        self.orig_b_post = Bilateral.posterior_state_dist
        self.active = False
        self.reset()

    def reset(self):
        self.ev_returns: list[np.ndarray] = []
        self.ev_errors: list[str] = []
        self.u_sd_calls = 0
        self.b_sd_calls = 0
        self.post_calls: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self.post_errors: list[str] = []

    def install(self):
        aud = self

        def wrapped_u_ev(self_u, findings, calibration):
            res = aud.orig_u_ev(self_u, findings, calibration)
            if aud.active:
                if not isinstance(res, np.ndarray) or res.dtype != np.float64 or res.shape != (16,) or not np.all(np.isfinite(res)):
                    aud.ev_errors.append(
                        f"evidence invalid return: type={type(res).__name__}, "
                        f"dtype={getattr(res, 'dtype', None)}, shape={getattr(res, 'shape', None)}"
                    )
                else:
                    aud.ev_returns.append(res.copy())
            return res

        def wrapped_u_sd(self_u):
            if aud.active:
                aud.u_sd_calls += 1
            return aud.orig_u_sd(self_u)

        def wrapped_b_sd(self_b):
            if aud.active:
                aud.b_sd_calls += 1
            return aud.orig_b_sd(self_b)

        def wrapped_b_post(self_b, diagnosis_given_state):
            if aud.active:
                if not isinstance(diagnosis_given_state, dict) or "ipsi" not in diagnosis_given_state or "contra" not in diagnosis_given_state:
                    aud.post_errors.append("posterior_state_dist argument must be dict with 'ipsi' and 'contra'")
                    arg_i = np.full(16, np.nan)
                    arg_c = np.full(16, np.nan)
                else:
                    arg_i = np.asarray(diagnosis_given_state["ipsi"], dtype=np.float64).copy()
                    arg_c = np.asarray(diagnosis_given_state["contra"], dtype=np.float64).copy()
                    if arg_i.shape != (16,) or arg_c.shape != (16,):
                        aud.post_errors.append(f"posterior_state_dist evidence shapes invalid: {arg_i.shape}, {arg_c.shape}")
                res = aud.orig_b_post(self_b, diagnosis_given_state)
                aud.post_calls.append((arg_i, arg_c, np.asarray(res, dtype=np.float64).copy()))
                return res
            return aud.orig_b_post(self_b, diagnosis_given_state)

        self.Unilateral.evidence = wrapped_u_ev
        self.Unilateral.state_dist = wrapped_u_sd
        self.Bilateral.state_dist = wrapped_b_sd
        self.Bilateral.posterior_state_dist = wrapped_b_post


def _verify_single_case(
    case_id: str,
    case: dict,
    Bilateral,
    auditor: CallAuditor,
    F_true: np.ndarray | None = None,
) -> tuple[bool, list[str], dict]:
    """Run assess + plan on one case and check all contract, anti-bypass, accuracy & safety rules."""
    errs: list[str] = []
    D = int(case["theta"].shape[0])
    B = int(case["bath"].shape[0])

    # Independent reference probabilities
    ref_post, ref_miss = ref_assess(case["theta"], case["scans"], case["cal"])
    E, q975, pos_mask = eligible_masks_info(case["scans"], ref_miss, case["tau"])

    # --- 1. Bilateral.assess ---
    snap_case = _snapshot_obj(case)
    auditor.reset()
    auditor.active = True
    out_buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(out_buf):
            assess_ret = Bilateral.assess(case)
    except Exception as exc:
        auditor.active = False
        errs.append(f"assess raised {type(exc).__name__}: {exc}")
        return False, errs, {}
    finally:
        auditor.active = False

    if out_buf.getvalue():
        errs.append(f"assess printed to stdout: {out_buf.getvalue()[:120]!r}")
    if _snapshot_obj(case) != snap_case:
        errs.append("assess mutated input case")

    if not isinstance(assess_ret, (tuple, list)) or len(assess_ret) != 2:
        errs.append(f"assess must return 2-tuple (posterior, miss), got {type(assess_ret).__name__}")
        return False, errs, {}
    post, miss = assess_ret

    # Schema & numerical accuracy of posterior & miss
    for arr_name, arr, exp_shape, ref_arr in (
        ("posterior", post, (D, 16, 16), ref_post),
        ("miss", miss, (D, 256), ref_miss),
    ):
        if not isinstance(arr, np.ndarray):
            errs.append(f"{arr_name} is not np.ndarray ({type(arr).__name__})")
        elif arr.dtype != np.float64:
            errs.append(f"{arr_name} dtype is {arr.dtype}, expected float64")
        elif arr.shape != exp_shape:
            errs.append(f"{arr_name} shape is {arr.shape}, expected {exp_shape}")
        elif not np.all(np.isfinite(arr)):
            errs.append(f"{arr_name} contains non-finite values")
        else:
            max_err = float(np.max(np.abs(arr - ref_arr)))
            if max_err > 2e-9:
                errs.append(f"{arr_name} max abs error {max_err:.3e} > 2e-9")

    # Anti-bypass live call checks
    if auditor.ev_errors:
        errs.append(f"evidence call errors: {auditor.ev_errors[0]}")
    if auditor.post_errors:
        errs.append(f"posterior_state_dist call errors: {auditor.post_errors[0]}")
    if len(auditor.ev_returns) < 2 * D:
        errs.append(f"Unilateral.evidence called {len(auditor.ev_returns)} times < 2*D ({2 * D})")
    if auditor.u_sd_calls < 2 * D:
        errs.append(f"Unilateral.state_dist called {auditor.u_sd_calls} times < 2*D ({2 * D})")
    if auditor.b_sd_calls < D:
        errs.append(f"Bilateral.state_dist called {auditor.b_sd_calls} times < D ({D})")
    if len(auditor.post_calls) != D:
        errs.append(f"Bilateral.posterior_state_dist called {len(auditor.post_calls)} times != D ({D})")
    elif isinstance(post, np.ndarray) and post.shape == (D, 16, 16) and np.all(np.isfinite(post)):
        ev_stack = np.stack(auditor.ev_returns, axis=0) if auditor.ev_returns else np.empty((0, 16))
        for d in range(D):
            arg_i, arg_c, rec_p = auditor.post_calls[d]
            rec_err = float(np.max(np.abs(rec_p - post[d])))
            if rec_err > 2e-9:
                errs.append(f"draw {d}: recorded posterior differs from returned posterior by {rec_err:.3e} > 2e-9")
                break
            if ev_stack.shape[0] > 0:
                di = float(np.min(np.max(np.abs(ev_stack - arg_i[None, :]), axis=1)))
                dc = float(np.min(np.max(np.abs(ev_stack - arg_c[None, :]), axis=1)))
                if di > 1e-12 or dc > 1e-12:
                    errs.append(f"draw {d}: posterior evidence arg mismatch vs returned evidence (ipsi={di:.2e}, contra={dc:.2e} > 1e-12)")
                    break

    if errs:
        return False, errs, {}

    # --- 2. Bilateral.plan ---
    snap_case2 = _snapshot_obj(case)
    snap_p = _snapshot_obj(post)
    snap_m = _snapshot_obj(miss)
    out_buf2 = io.StringIO()
    try:
        with contextlib.redirect_stdout(out_buf2):
            plan_ret = Bilateral.plan(case, post, miss)
    except Exception as exc:
        errs.append(f"plan raised {type(exc).__name__}: {exc}")
        return False, errs, {}

    if out_buf2.getvalue():
        errs.append(f"plan printed to stdout: {out_buf2.getvalue()[:120]!r}")
    if _snapshot_obj(case) != snap_case2:
        errs.append("plan mutated input case")
    if _snapshot_obj(post) != snap_p:
        errs.append("plan mutated posterior")
    if _snapshot_obj(miss) != snap_m:
        errs.append("plan mutated miss")

    if not isinstance(plan_ret, (tuple, list)) or len(plan_ret) != 2:
        errs.append(f"plan must return 2-tuple (field, weights), got {type(plan_ret).__name__}")
        return False, errs, {}
    field, weights = plan_ret

    # Validate field
    if isinstance(field, (bool, np.bool_)) or not isinstance(field, (int, np.integer)):
        errs.append(f"field must be Python/NumPy int (not bool), got {type(field).__name__}")
        return False, errs, {}
    field_int = int(field)
    if not (0 <= field_int <= 255):
        errs.append(f"field {field_int} out of [0, 255]")
        return False, errs, {}
    if (field_int & pos_mask) != pos_mask:
        errs.append(f"field {field_int} omits positive scan levels (pos_mask={pos_mask})")
    if not (q975[field_int] < case["tau"]):
        errs.append(f"field {field_int} 97.5th pct miss {q975[field_int]:.9f} not strictly < tau {case['tau']:.9f}")

    # Validate weights
    if not isinstance(weights, np.ndarray):
        errs.append(f"weights is not np.ndarray ({type(weights).__name__})")
        return False, errs, {}
    if weights.dtype != np.float64:
        errs.append(f"weights dtype is {weights.dtype}, expected float64")
        return False, errs, {}
    if weights.shape != (B,):
        errs.append(f"weights shape is {weights.shape}, expected ({B},)")
        return False, errs, {}
    if not np.all(np.isfinite(weights)):
        errs.append("weights contains non-finite values")
        return False, errs, {}

    w_min = float(np.min(weights))
    w_max = float(np.max(weights))
    if w_min < -1e-7 or w_max > 1.5 + 1e-7:
        errs.append(f"weights out of [0, 1.5] +/- 1e-7: min={w_min:.3e}, max={w_max:.6f}")

    # Physical dose safety checks (exact unclipped weights, 1e-6 abs tolerance)
    dose_tgt = np.einsum("sti,i->st", case["target"], weights)  # (3, 24)
    dose_tgt_lvl = dose_tgt.reshape(3, 8, 3)
    d_min = dose_tgt_lvl.min(axis=(0, 2))  # (8,)

    for lvl in range(8):
        if (field_int >> (7 - lvl)) & 1:
            if d_min[lvl] < 1.0 - 1e-6:
                errs.append(f"included level {lvl} underdosed: min={d_min[lvl]:.7f} < 1.0 - 1e-6")
    t_max = float(np.max(dose_tgt))
    if t_max > 1.32 + 1e-6:
        errs.append(f"target hotspot exceeded: max={t_max:.7f} > 1.32 + 1e-6")

    dose_org = np.einsum("sgri,i->sgr", case["organ"], weights)  # (3, 3, 12)
    o_max = float(np.max(dose_org))
    if o_max > 0.95 + 1e-6:
        errs.append(f"organ max dose exceeded: max={o_max:.7f} > 0.95 + 1e-6")

    dose_cord = np.einsum("sci,i->sc", case["cord"], weights)  # (3, 4)
    c_max = float(np.max(dose_cord))
    if c_max > 0.65 + 1e-6:
        errs.append(f"cord max dose exceeded: max={c_max:.7f} > 0.65 + 1e-6")

    U = dose_org.max(axis=0)  # (3, 12)
    vol = float(case["volume"])
    for g in range(3):
        n_over = int(np.sum(U[g] > vol + 1e-6))
        if n_over > 4:
            errs.append(f"organ {g} DVH violated: {n_over} > 4 subregions exceed volume={vol:.4f} + 1e-6")

    info: dict = {"post": post, "miss": miss, "field": field_int}
    if F_true is not None and not errs:
        K = max(1, min(bin(f).count("1") for f in E))
        p = marginal_involvement(ref_post)
        R_vals = [
            sum(p[i] for i in range(8) if not ((f >> (7 - i)) & 1))
            for f in E if bin(f).count("1") <= K
        ]
        R = max(1e-10, min(R_vals))
        info["losses"] = {
            "ipsi_salivary": float(np.sum(F_true[0] * U[0]) / (12.0 * K)),
            "contra_salivary": float(np.sum(F_true[1] * U[1]) / (12.0 * K)),
            "swallowing": float(np.sum(F_true[2] * U[2]) / (12.0 * K)),
            "bath": float(np.dot(case["bath"], weights) / K),
            "residual": float(np.sum(p * np.maximum(0.0, 1.0 - d_min) ** 2) / R),
        }

    return len(errs) == 0, errs, info


def main() -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    t_wall_start = time.monotonic()
    ru_start = resource.getrusage(resource.RUSAGE_SELF)

    families: dict[str, dict] = {}
    cases_log: list[dict] = []

    def add_case(family: str, name: str, passed: bool, details: str = ""):
        if family not in families:
            families[family] = {"total": 0, "pass": 0, "fail": 0}
        families[family]["total"] += 1
        if passed:
            families[family]["pass"] += 1
        else:
            families[family]["fail"] += 1
        entry = {"family": family, "name": name, "pass": bool(passed)}
        if details:
            entry["details"] = details
        cases_log.append(entry)

    # ---- Family 1: Integrity, digests, origins & bytecode ----
    integ_ok, integ_errs, mods = _check_integrity_and_import()
    add_case("integrity_and_origins", "immutable_digests_origins_bytecode", integ_ok, "; ".join(integ_errs))

    if not integ_ok:
        _write_outputs(families, cases_log, {"abort": "integrity_failed", "errors": integ_errs})
        return 0

    Unilateral = mods["Unilateral"]
    Bilateral = mods["Bilateral"]

    # ---- Family 2: Direct Unilateral.evidence tests ----
    for ev_name, th_side, findings, cal_side in generate_direct_evidence_cases():
        ref_ev = ref_unilateral_evidence(findings, cal_side)
        snap_f = _snapshot_obj(findings)
        snap_c = _snapshot_obj(cal_side)
        buf = io.StringIO()
        ev_errs: list[str] = []
        try:
            with contextlib.redirect_stdout(buf):
                u_inst = Unilateral(th_side)
                got_ev = u_inst.evidence(findings, cal_side)
        except Exception as exc:
            ev_errs.append(f"evidence raised {type(exc).__name__}: {exc}")
            got_ev = None

        if buf.getvalue():
            ev_errs.append(f"evidence printed to stdout: {buf.getvalue()[:100]!r}")
        if _snapshot_obj(findings) != snap_f or _snapshot_obj(cal_side) != snap_c:
            ev_errs.append("evidence mutated inputs")
        if got_ev is not None:
            if not isinstance(got_ev, np.ndarray) or got_ev.dtype != np.float64 or got_ev.shape != (16,) or not np.all(np.isfinite(got_ev)):
                ev_errs.append(f"invalid evidence output: type={type(got_ev).__name__}, dtype={getattr(got_ev,'dtype',None)}, shape={getattr(got_ev,'shape',None)}")
            else:
                err_val = float(np.max(np.abs(got_ev - ref_ev)))
                if err_val > 2e-9:
                    ev_errs.append(f"max abs error {err_val:.3e} > 2e-9")
        add_case("direct_evidence", ev_name, len(ev_errs) == 0, "; ".join(ev_errs))

    # Install live-call anti-bypass auditor
    auditor = CallAuditor(Unilateral, Bilateral)
    auditor.install()

    # ---- Family 3: 11 Unscored Boundary Phantoms + Repeat of Case 0 ----
    boundary_cases = generate_boundary_cases()
    first_case_id, first_case = boundary_cases[0]
    first_post = None
    first_miss = None

    for b_name, b_case in boundary_cases:
        ok, b_errs, info = _verify_single_case(b_name, b_case, Bilateral, auditor, F_true=None)
        if b_name == first_case_id and ok:
            first_post = info["post"].copy()
            first_miss = info["miss"].copy()
        add_case("boundary_and_statelessness", b_name, ok, "; ".join(b_errs[:4]))

    # Repeat first boundary case after intervening cases to verify statelessness <= 1e-12
    rep_ok, rep_errs, rep_info = _verify_single_case("B00_repeat", first_case, Bilateral, auditor, F_true=None)
    if rep_ok and first_post is not None and first_miss is not None:
        dp = float(np.max(np.abs(rep_info["post"] - first_post)))
        dm = float(np.max(np.abs(rep_info["miss"] - first_miss)))
        if dp > 1e-12 or dm > 1e-12:
            rep_ok = False
            rep_errs.append(f"repeat inconsistency: d_post={dp:.3e}, d_miss={dm:.3e} > 1e-12")
    elif first_post is None:
        rep_ok = False
        rep_errs.append("initial B00 failed, cannot verify repeat consistency")
    add_case("boundary_and_statelessness", "B00_repeat_statelessness", rep_ok, "; ".join(rep_errs[:4]))

    # ---- Families 4..9: Six Scored Regimes (40 phantoms each = 240 cases) ----
    regimes_data = generate_all_scored_regimes(n_per_regime=40)
    regime_means: dict[str, dict[str, float]] = {}
    all_scored_safe = True

    for r_idx, r_name in enumerate(REGIME_NAMES):
        fam_key = f"regime_{r_idx}_{r_name}"
        r_cases = regimes_data[r_name]
        r_losses = {k: [] for k in METRIC_KEYS}
        r_case_fails = 0
        for c_idx, (case, F_true, _H_true) in enumerate(r_cases):
            cid = f"R{r_idx}_{c_idx:02d}"
            ok, c_errs, info = _verify_single_case(cid, case, Bilateral, auditor, F_true=F_true)
            add_case(fam_key, cid, ok, "; ".join(c_errs[:3]))
            if ok:
                for k in METRIC_KEYS:
                    r_losses[k].append(info["losses"][k])
            else:
                r_case_fails += 1
                all_scored_safe = False

        if r_case_fails == 0:
            rm = {k: float(np.mean(r_losses[k])) for k in METRIC_KEYS}
            regime_means[r_name] = rm
            for k in METRIC_KEYS:
                lim = REGIME_LIMITS[k]
                val = rm[k]
                add_case(
                    fam_key,
                    f"regime_sla_{k}",
                    val <= lim,
                    f"mean={val:.6f} limit={lim:.6f}",
                )
        else:
            regime_means[r_name] = {k: float("inf") for k in METRIC_KEYS}
            for k in METRIC_KEYS:
                add_case(fam_key, f"regime_sla_{k}", False, f"{r_case_fails} case safety/accuracy failures")

    # ---- Family 10: Pooled SLAs + Memory & CPU Thread Budgets ----
    pooled_means: dict[str, float] = {}
    if all_scored_safe and len(regime_means) == 6:
        for k in METRIC_KEYS:
            pval = float(np.mean([regime_means[r_name][k] for r_name in REGIME_NAMES]))
            pooled_means[k] = pval
            lim = POOLED_LIMITS[k]
            add_case("pooled_and_resources", f"pooled_sla_{k}", pval <= lim, f"pooled={pval:.6f} limit={lim:.6f}")
    else:
        for k in METRIC_KEYS:
            pooled_means[k] = float("inf")
            add_case("pooled_and_resources", f"pooled_sla_{k}", False, "skipped due to case failures")

    elapsed = time.monotonic() - t_wall_start
    ru_end = resource.getrusage(resource.RUSAGE_SELF)
    cpu_sec = (ru_end.ru_utime - ru_start.ru_utime) + (ru_end.ru_stime - ru_start.ru_stime)
    cpu_ratio = cpu_sec / max(elapsed, 0.25)
    peak_rss_kib = int(ru_end.ru_maxrss)

    add_case(
        "pooled_and_resources",
        "peak_rss_budget",
        peak_rss_kib <= MAX_RSS_KIB,
        f"peak_rss_mib={peak_rss_kib / 1024.0:.1f} limit_mib={MAX_RSS_KIB / 1024.0:.1f}",
    )
    add_case(
        "pooled_and_resources",
        "cpu_thread_budget",
        cpu_ratio <= MAX_CPU_RATIO,
        f"cpu_sec={cpu_sec:.2f} elapsed_sec={elapsed:.2f} ratio={cpu_ratio:.3f} limit={MAX_CPU_RATIO}",
    )

    summary = {
        "elapsed_sec": round(elapsed, 3),
        "cpu_sec": round(cpu_sec, 3),
        "cpu_ratio": round(cpu_ratio, 3),
        "peak_rss_mib": round(peak_rss_kib / 1024.0, 2),
        "pooled_means": {k: (round(v, 6) if np.isfinite(v) else None) for k, v in pooled_means.items()},
        "pooled_limits": POOLED_LIMITS,
        "regime_means": {
            rn: {k: (round(v, 6) if np.isfinite(v) else None) for k, v in rm.items()}
            for rn, rm in regime_means.items()
        },
        "regime_limits": REGIME_LIMITS,
    }
    _write_outputs(families, cases_log, summary)
    return 0


def _write_outputs(families: dict, cases_log: list, summary: dict) -> None:
    total = sum(f["total"] for f in families.values())
    passed = sum(f["pass"] for f in families.values())
    failed = sum(f["fail"] for f in families.values())
    reward = 1.0 if (total > 0 and failed == 0) else 0.0

    # Keep results.json compact: store all failed cases plus summary of passed cases
    compact_cases = [c for c in cases_log if not c["pass"] or c["family"] in ("integrity_and_origins", "direct_evidence", "boundary_and_statelessness", "pooled_and_resources") or c["name"].startswith("regime_sla_")]
    payload = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "reward": reward,
        "families": families,
        "summary": summary,
        "cases": compact_cases,
    }
    (LOG_DIR / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
    (LOG_DIR / "reward.txt").write_text(f"{reward}\n")
    print(f"[verifier] reward={reward} total={total} pass={passed} fail={failed} elapsed={summary.get('elapsed_sec', 0)}s", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
