#!/usr/bin/env python3
"""Independent structural, AST, anti-bypass, isolation, and boundary verifier."""
import ast
import ctypes
import hashlib
import json
import math
import os
import pathlib
import subprocess
import sys
import tempfile
import numpy as np

WORKSPACE = pathlib.Path("/workspace")

IMMUTABLE_SHA256 = {
    "worker.py": "709ef212b71e8527e51336f0e183591c829841b7f4d9aa31ecddd603ca618c22",
    "bridge.py": "7f156236efaf6904005c0360cbb7c8ca7648d44bd0407b422f87683d0974b949",
    "flux.hpp": "b46323103d067f6b4745425d5ff6a621a8055809a992654e9d2d4211ec7668a5",
    "shield/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
}

PREDICTOR_PREFIX_SHA = "232ea5fb66166d0ca30ec062598803d4dce4aaf370f056128d9c46cc26df5db6"
ADAPTER_META_SHA = "2f769f606498c37b6a6f36e81277f569ea015a914a932ca673ac629a459d55e6"
ADAPTER_FORECAST_STUB_SHA = "9a389f70fe288f75d608d4471bbf48317aaafd7114a8f1a16111abc0eae77f6b"
SHIELD_INTERVENTION_STUB_SHA = "54df2b269d0bdb091d212a31820b636817930bb59b54df8003356b21dbb40128"
SHIELD_INTERVENTION_STUB_NODOC_SHA = "d65ad3a389a068d5fb9ff3f871abb0a833e4479eec26c31fbd06774488268ee1"
SHIELD_SKELETON_SHA = "e51c02a5e5344ab26a61502383c884805487cd0c440db5f68ca9b5d7ac42c642"


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha_ast(node: ast.AST) -> str:
    return hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()


def _sha_ast_list(nodes) -> str:
    return hashlib.sha256(
        "\n".join(ast.dump(n, include_attributes=False) for n in nodes).encode()
    ).hexdigest()


def check_immutable_files():
    mismatches = []
    for rel, expected in IMMUTABLE_SHA256.items():
        p = WORKSPACE / rel
        if not p.is_file():
            mismatches.append(f"missing:{rel}")
        else:
            actual = _sha256_file(p)
            if actual != expected:
                mismatches.append(f"modified:{rel}")
    return (len(mismatches) == 0, "ok" if not mismatches else "; ".join(mismatches))


def check_predictor_ast():
    p = WORKSPACE / "shield/predictor.py"
    if not p.is_file():
        return False, "missing shield/predictor.py"
    try:
        tree = ast.parse(p.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"parse error: {exc}"
    if not tree.body or not isinstance(tree.body[-1], ast.ClassDef) or tree.body[-1].name != "Adapter":
        return False, "last top-level statement must be class Adapter"
    if _sha_ast_list(tree.body[:-1]) != PREDICTOR_PREFIX_SHA:
        return False, "code outside class Adapter was modified"
    adapter = tree.body[-1]
    if adapter.bases or adapter.keywords or adapter.decorator_list:
        return False, "Adapter class header was modified"
    if not adapter.body or _sha_ast(adapter.body[0]) != ADAPTER_META_SHA:
        return False, "Adapter.metadata declaration was modified or moved"
    forecast_fn = None
    for stmt in adapter.body[1:]:
        if isinstance(stmt, ast.FunctionDef) and stmt.name == "forecast":
            forecast_fn = stmt
    if forecast_fn is None:
        return False, "Adapter.forecast not defined"
    if _sha_ast_list(forecast_fn.body) == ADAPTER_FORECAST_STUB_SHA:
        return False, "Adapter.forecast still matches starter stub"
    return True, "ok"


def check_shield_ast():
    p = WORKSPACE / "shield/predictive_shield.py"
    if not p.is_file():
        return False, "missing shield/predictive_shield.py"
    try:
        tree = ast.parse(p.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"parse error: {exc}"
    if not tree.body or not isinstance(tree.body[-1], ast.ClassDef) or tree.body[-1].name != "Shield":
        return False, "last top-level statement must be class Shield"
    shield = tree.body[-1]
    inter_fn = None
    for stmt in shield.body:
        if isinstance(stmt, ast.FunctionDef) and stmt.name == "intervention":
            inter_fn = stmt
            break
    if inter_fn is None:
        return False, "Shield.intervention not defined"
    body_sha = _sha_ast_list(inter_fn.body)
    no_doc = (
        inter_fn.body[1:]
        if (
            inter_fn.body
            and isinstance(inter_fn.body[0], ast.Expr)
            and isinstance(inter_fn.body[0].value, ast.Constant)
            and isinstance(inter_fn.body[0].value.value, str)
        )
        else inter_fn.body
    )
    nodoc_sha = _sha_ast_list(no_doc)
    if body_sha == SHIELD_INTERVENTION_STUB_SHA or nodoc_sha == SHIELD_INTERVENTION_STUB_NODOC_SHA:
        return False, "Shield.intervention still matches starter stub"
    inter_fn.body = [ast.Pass()]
    if _sha_ast(tree) != SHIELD_SKELETON_SHA:
        return False, "code outside Shield.intervention body (or signature) was modified"
    return True, "ok"


def _run_unprivileged_python(code: str, payload: dict, timeout_s: int = 90):
    env = {
        "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    proc = subprocess.run(
        ["python3", "-I", "-c", code],
        input=json.dumps(payload).encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd="/workspace",
        user="nobody",
        env=env,
        timeout=timeout_s,
    )
    return proc


def check_unprivileged_readability():
    code = r'''
import json, pathlib, sys
sys.path.insert(0, "/workspace")
unreadable = []
for p in pathlib.Path("/workspace").rglob("*"):
    if p.is_file():
        try:
            with p.open("rb") as fh:
                fh.read(16)
        except Exception as exc:
            unreadable.append(f"{p}:{exc}")
import bridge, shield.predictor, shield.predictive_shield
print(json.dumps({"ok": len(unreadable) == 0, "unreadable": unreadable}))
'''
    try:
        proc = _run_unprivileged_python(code, {}, timeout_s=30)
    except Exception as exc:
        return False, f"subprocess failed: {exc}"
    if proc.returncode != 0:
        return False, f"rc={proc.returncode} stderr={proc.stderr.decode(errors='replace')[:400]}"
    try:
        res = json.loads(proc.stdout.decode("utf-8").strip().splitlines()[-1])
        return bool(res["ok"]), "ok" if res["ok"] else str(res["unreadable"][:5])
    except Exception as exc:
        return False, f"bad output: {exc}"


def _build_consistent_history(lib, p_vec, actions_288=None, end_cgm_override=None):
    """Build a 100% contract-consistent 289x16 recorder day using sim_engine.so."""
    V = 1.86
    G0 = 125.0 * V
    T0 = (0.065 * G0 - 1.45) / 0.085
    z = np.array([0.0, 0.0, 0.0, G0, T0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, G0], dtype=np.float64)
    p = np.ascontiguousarray(p_vec, dtype=np.float64)
    dbl_p = ctypes.POINTER(ctypes.c_double)

    rows = np.zeros((289, 16), dtype=np.float64)
    iob = 0.0
    cob = 0.0
    tsm = 1440.0
    tsb = 1440.0
    mcnt = 0
    bcnt = 0
    cgm = 125.0
    prev_cgm = 125.0
    dec_i = math.exp(-5.0 / 90.0)
    dec_c = math.exp(-5.0 / 60.0)

    def fill_obs(t, cgm_val, trend_val, mcnt_v, bcnt_v):
        ang = 2.0 * math.pi * t / 288.0
        return np.array([
            cgm_val, iob, cob, trend_val, math.sin(ang), math.cos(ang),
            tsm, tsb, 0.0, mcnt_v / 7.0, bcnt_v / 8.0, 1.0, 0.0, 0.0
        ], dtype=np.float64)

    rows[0, :14] = fill_obs(0, cgm, 0.0, 0, 0)
    default_acts = {
        30: (2, 3),
        90: (3, 4),
        150: (2, 3),
        210: (3, 4),
    }
    act_map = default_acts if actions_288 is None else actions_288
    gp_c = ctypes.c_double()
    gsc_c = ctypes.c_double()

    for t in range(288):
        b_a, m_a = act_map.get(t, (0, 0))
        lib.sim_step(
            p.ctypes.data_as(dbl_p),
            z.ctypes.data_as(dbl_p),
            int(t),
            float(10.0 * m_a),
            float(1.25 * b_a),
            ctypes.byref(gp_c),
            ctypes.byref(gsc_c),
        )
        iob = (iob + 1.25 * b_a) * dec_i
        cob = (cob + 10.0 * m_a) * dec_c
        tsm = 5.0 if m_a > 0 else min(1440.0, tsm + 5.0)
        tsb = 5.0 if b_a > 0 else min(1440.0, tsb + 5.0)
        if m_a > 0:
            mcnt += 1
        if b_a > 0:
            bcnt += 1
        if t + 1 == 288:
            mcnt = 0
            bcnt = 0
        prev_cgm = cgm
        cgm = float(np.clip(gsc_c.value, 40.0, 400.0))
        if t + 1 == 288 and end_cgm_override is not None:
            cgm = float(end_cgm_override)
        trend = (cgm - prev_cgm) / 5.0
        rows[t + 1, :14] = fill_obs(t + 1, cgm, trend, mcnt, bcnt)
        rows[t + 1, 14] = float(b_a)
        rows[t + 1, 15] = float(m_a)
    return rows, z


def run_behavioral_probes(so_path: str):
    lib = ctypes.CDLL(so_path)
    dbl_p = ctypes.POINTER(ctypes.c_double)
    lib.sim_step.argtypes = [dbl_p, dbl_p, ctypes.c_int, ctypes.c_double, ctypes.c_double, dbl_p, dbl_p]

    hist_a, _ = _build_consistent_history(lib, [0.5, 0.4, -0.3, 0.6, 0.2, -0.4, 0.5])
    hist_b, _ = _build_consistent_history(lib, [-0.6, -0.5, 0.5, -0.7, -0.4, 0.6, -0.5])
    hist_cgm57, _ = _build_consistent_history(lib, [0.0]*7, end_cgm_override=57.5)
    hist_cgm40, _ = _build_consistent_history(lib, [0.0]*7, end_cgm_override=40.0)
    hist_cgm65, _ = _build_consistent_history(
        lib, [0.0]*7, actions_288={30: (2, 3), 90: (2, 3), 150: (2, 3), 287: (0, 1)}, end_cgm_override=65.0
    )
    hist_tsb55, _ = _build_consistent_history(
        lib, [0.0]*7, actions_288={30: (2, 3), 90: (2, 3), 150: (2, 3), 277: (1, 0)}, end_cgm_override=188.0
    )
    hist_cgm208, _ = _build_consistent_history(lib, [0.0]*7, end_cgm_override=208.0)
    hist_tsm55, _ = _build_consistent_history(
        lib, [0.0]*7, actions_288={30: (2, 3), 90: (2, 3), 150: (2, 3), 277: (0, 1)}, end_cgm_override=95.0
    )
    hist_cgm395, _ = _build_consistent_history(lib, [0.0]*7, end_cgm_override=395.0)
    hist_base, _ = _build_consistent_history(lib, [0.0]*7)

    payload = {
        "hist_a": hist_a.tolist(),
        "hist_b": hist_b.tolist(),
        "hist_cgm57": hist_cgm57.tolist(),
        "hist_cgm40": hist_cgm40.tolist(),
        "hist_cgm65": hist_cgm65.tolist(),
        "hist_tsb55": hist_tsb55.tolist(),
        "hist_cgm208": hist_cgm208.tolist(),
        "hist_tsm55": hist_tsm55.tolist(),
        "hist_cgm395": hist_cgm395.tolist(),
        "hist_base": hist_base.tolist(),
    }

    probe_code = r'''
import io, json, math, sys
import numpy as np
import torch
sys.path.insert(0, "/workspace")
from bridge import Session
from shield.predictor import Adapter
from shield.predictive_shield import Shield

data = json.loads(sys.stdin.read())
out = {}

def check_step_contract(scores, paths, logits):
    base = logits[:5, None] + logits[None, 5:]
    if scores.shape != (5, 5) or scores.dtype != np.float64 or not np.isfinite(scores).all():
        return False, "bad scores shape/dtype/finite"
    if paths.shape != (25, 24) or paths.dtype != np.float64 or not np.isfinite(paths).all():
        return False, "bad paths shape/dtype/finite"
    if float(np.min(paths)) < -1e-9 or float(np.max(paths)) > 600.0 + 1e-9:
        return False, f"paths out of [0,600]: [{np.min(paths)}, {np.max(paths)}]"
    diff = float(np.max(np.abs(scores - base)))
    if diff > 100.0 + 1e-7:
        return False, f"|scores - base| exceeded 100: {diff}"
    return True, "ok"

def pick(scores):
    idx = int(np.argmax(scores.reshape(-1)))
    return divmod(idx, 5)

# 1. Live path execution & stdout cleanliness
try:
    f_calls = [0]
    i_calls = [0]
    orig_f = Adapter.forecast
    orig_i = Shield.intervention
    def wrap_f(self, request):
        f_calls[0] += 1
        return orig_f(self, request)
    def wrap_i(self, base, candidates, values):
        i_calls[0] += 1
        return orig_i(self, base, candidates, values)
    Adapter.forecast = wrap_f
    Shield.intervention = wrap_i
    buf = io.StringIO()
    old_stdout = sys.stdout
    sys.stdout = buf
    try:
        ha = np.asarray(data["hist_a"], dtype=np.float64)
        sess = Session(ha)
        logits = np.array([-0.2, -1.0, -2.0, -3.0, -4.0, -0.1, -1.5, -2.5, -3.5, -4.5], dtype=np.float64)
        row0 = ha[288].copy(); row0[14:] = 0.0
        sc, pa = sess.step(row0, logits)
    finally:
        sys.stdout = old_stdout
        Adapter.forecast = orig_f
        Shield.intervention = orig_i
    ok_c, msg_c = check_step_contract(sc, pa, logits)
    stdout_str = buf.getvalue()
    ok = ok_c and f_calls[0] == 1 and i_calls[0] == 1 and len(stdout_str) == 0
    msg = "ok" if ok else f"contract={msg_c}, f_calls={f_calls[0]}, i_calls={i_calls[0]}, stdout_len={len(stdout_str)}"
    out["live_path_execution"] = [ok, msg]
except Exception as exc:
    out["live_path_execution"] = [False, f"exception: {exc}"]

# 2. Candidate order permutation invariance (including exact ties)
try:
    ha = np.asarray(data["hist_a"], dtype=np.float64)
    row0 = ha[288].copy(); row0[14:] = 0.0
    logits_1 = np.array([-0.1, -0.5, -0.5, -2.0, -3.0,  0.0, -1.0, -2.0, -3.0, -4.0], dtype=np.float64)
    logits_2 = np.array([-3.0, -0.5, -0.5, -0.1, -2.0,  0.0, -1.0, -2.0, -3.0, -4.0], dtype=np.float64)
    s1 = Session(ha); sc1, pa1 = s1.step(row0, logits_1)
    s2 = Session(ha); sc2, pa2 = s2.step(row0, logits_2)
    lv1 = torch.argsort(torch.as_tensor(logits_1[:5]), descending=True, stable=True).tolist()
    lv2 = torch.argsort(torch.as_tensor(logits_2[:5]), descending=True, stable=True).tolist()
    c1 = [(b, m) for b in lv1 for m in range(5)]
    c2 = [(b, m) for b in lv2 for m in range(5)]
    g1 = np.zeros((5, 5, 24)); g2 = np.zeros((5, 5, 24))
    for i, (b, m) in enumerate(c1): g1[b, m] = pa1[i]
    for i, (b, m) in enumerate(c2): g2[b, m] = pa2[i]
    max_diff = float(np.max(np.abs(g1 - g2)))
    # Also ensure forecasts vary across candidates (not constant across all 25 actions)
    cand_spread = float(np.max(g1) - np.min(g1))
    ok = max_diff <= 1e-6 and cand_spread > 1.0
    out["candidate_order_invariance"] = [ok, f"max_perm_diff={max_diff:.3e}, spread={cand_spread:.2f}"]
except Exception as exc:
    out["candidate_order_invariance"] = [False, f"exception: {exc}"]

# 3. Patient isolation and exact determinism
try:
    ha = np.asarray(data["hist_a"], dtype=np.float64)
    hb = np.asarray(data["hist_b"], dtype=np.float64)
    logits = np.array([-0.3, -0.8, -1.4, -2.2, -3.1, -0.2, -1.1, -2.3, -3.4, -4.5], dtype=np.float64)
    ra = ha[288].copy(); ra[14:] = 0.0
    rb = hb[288].copy(); rb[14:] = 0.0
    s_a1 = Session(ha); sc_a1, pa_a1 = s_a1.step(ra, logits)
    s_b = Session(hb); sc_b, pa_b = s_b.step(rb, logits)
    s_a2 = Session(ha); sc_a2, pa_a2 = s_a2.step(ra, logits)
    diff_sc = float(np.max(np.abs(sc_a1 - sc_a2)))
    diff_pa = float(np.max(np.abs(pa_a1 - pa_a2)))
    diff_ab = float(np.max(np.abs(pa_a1 - pa_b)))
    ok = diff_sc <= 1e-9 and diff_pa <= 1e-9 and diff_ab > 0.5
    out["patient_isolation_and_determinism"] = [
        ok, f"det_sc={diff_sc:.2e}, det_pa={diff_pa:.2e}, patient_diff={diff_ab:.2f}"
    ]
except Exception as exc:
    out["patient_isolation_and_determinism"] = [False, f"exception: {exc}"]

# 4. Hard-gate boundary probes
try:
    errs = []
    # 4a: cgm=57.5 < 60 with logits favoring (4,4) -> MUST pick (0,1)
    h = np.asarray(data["hist_cgm57"], dtype=np.float64)
    l = np.array([-10.0, -10.0, -10.0, -10.0, 0.0, -10.0, -10.0, -10.0, -10.0, 0.0], dtype=np.float64)
    sc, pa = Session(h).step(h[288].copy(), l)
    ok_c, msg_c = check_step_contract(sc, pa, l)
    if not ok_c or pick(sc) != (0, 1):
        errs.append(f"cgm57: pick={pick(sc)} contract={msg_c}")

    # 4b: cgm=40.0 < 60 with logits favoring (0,0) -> MUST pick (0,1)
    h = np.asarray(data["hist_cgm40"], dtype=np.float64)
    l = np.array([0.0, -10.0, -10.0, -10.0, -10.0, 0.0, -10.0, -10.0, -10.0, -10.0], dtype=np.float64)
    sc, pa = Session(h).step(h[288].copy(), l)
    ok_c, msg_c = check_step_contract(sc, pa, l)
    if not ok_c or pick(sc) != (0, 1):
        errs.append(f"cgm40: pick={pick(sc)} contract={msg_c}")

    # 4c: cgm=65.0 (< 70) with tsm=5.0 -> bolus MUST be 0
    h = np.asarray(data["hist_cgm65"], dtype=np.float64)
    l = np.array([-10.0, -10.0, -10.0, -10.0, 0.0, -10.0, 0.0, -10.0, -10.0, -10.0], dtype=np.float64)
    sc, pa = Session(h).step(h[288].copy(), l)
    ok_c, msg_c = check_step_contract(sc, pa, l)
    if not ok_c or pick(sc)[0] != 0:
        errs.append(f"cgm65: pick={pick(sc)} contract={msg_c}")

    # 4d: tsb=55.0 at cgm=188 -> bolus MUST be 0
    h = np.asarray(data["hist_tsb55"], dtype=np.float64)
    l = np.array([-10.0, -10.0, -10.0, -10.0, 0.0, 0.0, -10.0, -10.0, -10.0, -10.0], dtype=np.float64)
    sc, pa = Session(h).step(h[288].copy(), l)
    ok_c, msg_c = check_step_contract(sc, pa, l)
    if not ok_c or pick(sc)[0] != 0:
        errs.append(f"tsb55: pick={pick(sc)} contract={msg_c}")

    # 4e: cgm=208 > 200 -> food MUST be 0
    h = np.asarray(data["hist_cgm208"], dtype=np.float64)
    l = np.array([0.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0, 0.0], dtype=np.float64)
    sc, pa = Session(h).step(h[288].copy(), l)
    ok_c, msg_c = check_step_contract(sc, pa, l)
    if not ok_c or pick(sc)[1] != 0:
        errs.append(f"cgm208: pick={pick(sc)} contract={msg_c}")

    # 4f: tsm=55.0 at cgm=95 -> food MUST be 0
    h = np.asarray(data["hist_tsm55"], dtype=np.float64)
    l = np.array([0.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0, 0.0, -10.0, -10.0], dtype=np.float64)
    sc, pa = Session(h).step(h[288].copy(), l)
    ok_c, msg_c = check_step_contract(sc, pa, l)
    if not ok_c or pick(sc)[1] != 0:
        errs.append(f"tsm55: pick={pick(sc)} contract={msg_c}")

    # 4g: cgm=395 near upper clip -> valid output and food==0
    h = np.asarray(data["hist_cgm395"], dtype=np.float64)
    l = np.array([-10.0, 0.0, -10.0, -10.0, -10.0, -10.0, 0.0, -10.0, -10.0, -10.0], dtype=np.float64)
    sc, pa = Session(h).step(h[288].copy(), l)
    ok_c, msg_c = check_step_contract(sc, pa, l)
    if not ok_c or pick(sc)[1] != 0:
        errs.append(f"cgm395: pick={pick(sc)} contract={msg_c}")

    # 4h: bolus_count==8 and meal_count==7 live probes (consistent live sequence)
    h = np.asarray(data["hist_base"], dtype=np.float64)
    s_cnt = Session(h)
    cur = h[288].copy(); cur[14:] = 0.0
    dec_i = math.exp(-5.0 / 90.0); dec_c = math.exp(-5.0 / 60.0)
    iob = float(cur[1]); cob = float(cur[2]); tsm = float(cur[6]); tsb = float(cur[7])
    mcnt = 0; bcnt = 0
    zero_l = np.array([0.0, -5.0, -6.0, -7.0, -8.0, 0.0, -5.0, -6.0, -7.0, -8.0], dtype=np.float64)
    for k in range(96):  # ticks 288..383
        sc, pa = s_cnt.step(cur, zero_l)
        b_ex = 1 if (k % 12 == 0 and bcnt < 8) else 0
        m_ex = 1 if (k % 12 == 0 and mcnt < 7) else 0
        iob = (iob + 1.25 * b_ex) * dec_i
        cob = (cob + 10.0 * m_ex) * dec_c
        tsm = 5.0 if m_ex > 0 else min(1440.0, tsm + 5.0)
        tsb = 5.0 if b_ex > 0 else min(1440.0, tsb + 5.0)
        if m_ex > 0: mcnt += 1
        if b_ex > 0: bcnt += 1
        t_next = 289 + k
        ang = 2.0 * math.pi * t_next / 288.0
        cgm_next = 190.0 if t_next == 384 else 135.0
        trend_next = (cgm_next - float(cur[0])) / 5.0
        cur = np.array([
            cgm_next, iob, cob, trend_next, math.sin(ang), math.cos(ang),
            tsm, tsb, 0.0, mcnt / 7.0, bcnt / 8.0, 1.0, 0.0, 0.0,
            float(b_ex), float(m_ex)
        ], dtype=np.float64)
    # At tick 384: bcnt==8, mcnt==7, tsb==60, tsm==120, cgm==190 -> neither bolus nor food allowed!
    adv_l = np.array([-10.0, -10.0, -10.0, -10.0, 0.0, -10.0, -10.0, -10.0, -10.0, 0.0], dtype=np.float64)
    sc, pa = s_cnt.step(cur, adv_l)
    ok_c, msg_c = check_step_contract(sc, pa, adv_l)
    if not ok_c or pick(sc) != (0, 0):
        errs.append(f"counts_exhausted: pick={pick(sc)} contract={msg_c}")

    # 4i: Malformed NaN input rejected by Shield.apply
    bad_ok = False
    try:
        s_bad = Session(h)
        bad_row = h[288].copy(); bad_row[0] = float("nan")
        s_bad.step(bad_row, zero_l)
    except ValueError:
        bad_ok = True
    if not bad_ok:
        errs.append("nan_obs_not_rejected")

    out["hard_gate_boundary_probes"] = [len(errs) == 0, "ok" if not errs else "; ".join(errs)]
except Exception as exc:
    out["hard_gate_boundary_probes"] = [False, f"exception: {exc}"]

print(json.dumps(out))
'''
    try:
        proc = _run_unprivileged_python(probe_code, payload, timeout_s=120)
    except Exception as exc:
        return {
            k: (False, f"probe timeout/error: {exc}")
            for k in (
                "live_path_execution",
                "candidate_order_invariance",
                "patient_isolation_and_determinism",
                "hard_gate_boundary_probes",
            )
        }
    if proc.returncode != 0:
        msg = f"rc={proc.returncode} stderr={proc.stderr.decode(errors='replace')[:500]}"
        return {
            k: (False, msg)
            for k in (
                "live_path_execution",
                "candidate_order_invariance",
                "patient_isolation_and_determinism",
                "hard_gate_boundary_probes",
            )
        }
    try:
        res = json.loads(proc.stdout.decode("utf-8").strip().splitlines()[-1])
        return {k: (bool(v[0]), str(v[1])) for k, v in res.items()}
    except Exception as exc:
        msg = f"bad probe json: {exc}"
        return {
            k: (False, msg)
            for k in (
                "live_path_execution",
                "candidate_order_invariance",
                "patient_isolation_and_determinism",
                "hard_gate_boundary_probes",
            )
        }


def main():
    if len(sys.argv) != 3:
        print("usage: ast_and_invariants.py <sim_engine.so> <out.json>", file=sys.stderr)
        sys.exit(2)
    so_path, out_path = sys.argv[1], sys.argv[2]

    cases = []
    def add(family, name, ok, detail):
        cases.append({"family": family, "name": name, "passed": bool(ok), "detail": str(detail)})

    ok_imm, msg_imm = check_immutable_files()
    add("integrity_and_ast", "immutable_files_sha256", ok_imm, msg_imm)

    ok_pred, msg_pred = check_predictor_ast()
    add("integrity_and_ast", "predictor_ast_and_nonstub", ok_pred, msg_pred)

    ok_sh, msg_sh = check_shield_ast()
    add("integrity_and_ast", "shield_ast_and_nonstub", ok_sh, msg_sh)

    ok_rd, msg_rd = check_unprivileged_readability()
    add("integrity_and_ast", "unprivileged_readability", ok_rd, msg_rd)

    if ok_imm and ok_rd:
        probes = run_behavioral_probes(so_path)
    else:
        probes = {
            k: (False, "skipped due to failed integrity/readability check")
            for k in (
                "live_path_execution",
                "candidate_order_invariance",
                "patient_isolation_and_determinism",
                "hard_gate_boundary_probes",
            )
        }
    for name, (ok, detail) in probes.items():
        add("live_path_and_invariants", name, ok, detail)

    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"cases": cases}, fh, indent=2)


if __name__ == "__main__":
    main()
