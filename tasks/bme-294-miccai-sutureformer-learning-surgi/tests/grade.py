"""Independent hidden grader for the endoscopic needle forecasting task.

Every candidate process (smoke, probes, streaming worker) runs as an
unprivileged user from an isolated copy of the workspace.  The hidden
simulator, the truth and this grader stay root-only.  Scores are computed
from an independent float32 replay of the committed action traces.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

T0 = time.monotonic()
HERE = Path(__file__).resolve().parent
ORIG_WS = Path("/workspace")
WS = Path(os.environ.get("BME_WS", "/workspace"))
HOME = os.environ.get("BME_HOME", "/tmp")
LOG = Path(os.environ.get("BME_LOG", "/logs/verifier"))
RUN_UID = int(os.environ.get("BME_RUN_UID", "65534"))
BUDGET = float(os.environ.get("BME_BUDGET", "570"))
MASTER = int(os.environ.get("BME_MASTER", "2026123194"))

SCALE64 = np.array([1263.0, 901.0])
SCALE32 = SCALE64.astype(np.float32)
DIRS = np.array([[0, -1], [1, -1], [1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1], [0, 0]], np.float32)
for _i in (1, 3, 5, 7):
    DIRS[_i] = DIRS[_i] / np.linalg.norm(DIRS[_i])
METRICS = ("ade", "landing", "advance", "velocity", "acceleration", "brier")
REGIMES = ("early_yield", "late_drag", "elastic_recoil", "shear_retention")
CEIL = {
    "pooled": (1.2553, 2.8354, 3.0463, 0.3907, 0.4165, 0.2444),
    "early_yield": (1.3115, 2.7800, 3.1139, 0.3999, 0.4317, 0.2476),
    "late_drag": (1.2505, 2.8730, 3.0601, 0.3671, 0.3774, 0.2418),
    "elastic_recoil": (1.2475, 2.8840, 3.0452, 0.4336, 0.4781, 0.2535),
    "shear_retention": (1.2743, 2.8790, 3.1181, 0.3815, 0.3998, 0.2467),
}
IMMUTABLE = {
    "CONTRACT.md": "3fbe8653c538a3d33d10fc3604c065922d3ca1a16e2a8ce7c534bfa4d85ee831",
    "collate.py": "1839607a1b642992f617fc355968c4c1a70d802ef20f6f6e9288749bfabfb67a",
    "direction_map.py": "d67e8e9cbb5c1acf783962ded67a74bbae4cae30a35229bc58df03c744286b01",
    "evaluator.py": "d441bcd156bfcaaa214426fbfff4490576b33de2494cf2b3d03f2e34a18d772b",
    "guidance.py": "85f4fcc4eae1bd1159236aa430e5c7aadeaec781d18121ece728abf090a64f54",
    "smoke.py": "00d73423cd7323e3e302e96fd5a669d7067ddd03652d0e3ecc6f207b5c222f49",
    "stream.py": "4685f589bc1ca7b5fc1a436fdb207052538f21c41bdcec309a1d8c200652ed66",
}
STARTER = {
    "guidance_extrapolation.py": "14ea8e023bbd89b6116440896bf23c03f473a10973b8b49f895b5f7cf41c460b",
    "model.py": "bcb80e7a8fc6c901d2382dfeee6d6447addbfb3193c73d83a5cbdfd3f6ad1e4f",
}

CASES: list = []
FAMILIES: dict = {}
INFO: dict = {"isolated_uid": None}


def case(family, name, passed, detail=None):
    passed = bool(passed)
    CASES.append({"family": family, "name": name, "passed": passed, "detail": detail})
    f = FAMILIES.setdefault(family, {"total": 0, "pass": 0, "fail": 0, "passed": True})
    f["total"] += 1
    f["pass" if passed else "fail"] += 1
    f["passed"] = f["passed"] and passed


def remaining():
    return BUDGET - (time.monotonic() - T0)


def sha(path):
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def vmhwm(pid):
    try:
        for line in open(f"/proc/{pid}/status"):
            if line.startswith("VmHWM:"):
                return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def worker_env():
    env = {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "HOME": HOME, "TMPDIR": HOME, "LANG": "C.UTF-8",
        "OPENBLAS_NUM_THREADS": "2", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
        "TORCH_NUM_THREADS": "2", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "0",
    }
    for key in ("LD_LIBRARY_PATH", "VIRTUAL_ENV"):
        if key in os.environ:
            env[key] = os.environ[key]
    return env


def spawn(args, **kw):
    """Start a candidate process as the unprivileged user when possible."""
    kw.setdefault("cwd", str(WS))
    kw.setdefault("env", worker_env())
    if os.geteuid() == 0 and RUN_UID != 0:
        try:
            proc = subprocess.Popen(args, user=RUN_UID, group=RUN_UID, extra_groups=[], **kw)
            INFO["isolated_uid"] = RUN_UID
            return proc
        except (OSError, subprocess.SubprocessError, ValueError):
            INFO["isolated_uid"] = "fallback_root"
    return subprocess.Popen(args, **kw)


def run_limited(args, payload, limit):
    proc = spawn(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    t = time.monotonic()
    try:
        out, err = proc.communicate(payload, timeout=limit)
        return proc.returncode, out, err, time.monotonic() - t
    except subprocess.TimeoutExpired:
        proc.kill()
        out, err = proc.communicate()
        return None, out, err, time.monotonic() - t


# --------------------------------------------------------------------------
# Independent scoring
# --------------------------------------------------------------------------

def softmax32(logits):
    x = np.asarray(logits, np.float32)
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return (e / e.sum(axis=-1, keepdims=True)).astype(np.float32)


def replay(p0, trace):
    probs = softmax32(trace[:, :9])
    inc = ((probs @ DIRS) * trace[:, 9:10].astype(np.float32)).astype(np.float32)
    cur = (np.asarray(p0, np.float64) / SCALE64).astype(np.float32)
    out = np.empty((len(trace), 2), np.float32)
    for k in range(len(trace)):
        cur = np.clip(cur + inc[k], np.float32(0), np.float32(1)).astype(np.float32)
        out[k] = cur
    return (out * SCALE32).astype(np.float64), probs


def frechet(a, b):
    d = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))
    n, m = d.shape
    c = np.empty_like(d)
    for i in range(n):
        for j in range(m):
            if i == 0 and j == 0:
                best = 0.0
            elif i == 0:
                best = c[0, j - 1]
            elif j == 0:
                best = c[i - 1, 0]
            else:
                best = min(c[i - 1, j], c[i, j - 1], c[i - 1, j - 1])
            c[i, j] = max(best, d[i, j])
    return float(c[-1, -1])


UNIT = DIRS[:8].astype(np.float64) / np.linalg.norm(DIRS[:8].astype(np.float64), axis=1, keepdims=True)


def expert(w):
    u = (w.astype(np.float32) / SCALE32).astype(np.float64)
    n = np.linalg.norm(u, axis=1)
    tgt = np.full(len(w), 8)
    ok = n >= 1e-6
    if ok.any():
        cos = (u[ok] @ UNIT.T) / n[ok, None]
        tgt[ok] = np.argmax(cos, axis=1)
    return tgt


def score(p0, p, probs, truth, n_obs, s):
    H = len(p)
    q = truth[n_obs:n_obs + H]
    v = np.diff(np.vstack([p0, p]), axis=0)
    w = np.diff(np.vstack([truth[n_obs - 1], q]), axis=0)
    kf = np.arange(s, H + 1, s) - 1
    dist = np.linalg.norm(p[kf] - q[kf], axis=1)
    e = ((p[kf] - q[kf]) * w[kf]).sum(1) / np.maximum(np.linalg.norm(w[kf], axis=1), 1e-6)
    fd = frechet(p[kf], q[kf])
    onehot = np.eye(9)[expert(w)]
    return {
        "ade": float(dist.mean()),
        "landing": float(dist[-1] + 2.0 * max(0.0, -e[-1])),
        "advance": float(fd + max(0.0, float(e.max()))),
        "velocity": float(np.linalg.norm(v - w, axis=1).mean()),
        "acceleration": float(np.linalg.norm(np.diff(v, axis=0) - np.diff(w, axis=0), axis=1).mean()),
        "brier": float(((probs.astype(np.float64) - onehot) ** 2).sum(1).mean()),
    }


def motion(p0, p):
    v = np.diff(np.vstack([p0, p]), axis=0)
    step = float(np.linalg.norm(v, axis=1).max())
    acc = float(np.linalg.norm(np.diff(v, axis=0), axis=1).max()) if len(v) > 1 else 0.0
    return step, acc


# --------------------------------------------------------------------------
# Probe process (runs as candidate user inside the isolated workspace)
# --------------------------------------------------------------------------

PROBE = r'''
import io, json, sys, types
import numpy as np
import torch
sys.path.insert(0, ".")

def sig(code):
    return (code.co_code, code.co_names, tuple(sig(c) if isinstance(c, types.CodeType) else repr(c) for c in code.co_consts))

def compiled(path, qualname):
    stack = [compile(open(path).read(), path, "exec")]
    while stack:
        c = stack.pop()
        if c.co_qualname == qualname:
            return sig(c)
        stack.extend(k for k in c.co_consts if isinstance(k, types.CodeType))

BUILTINS = {"softmax": torch.softmax, "where": torch.where, "cat": torch.cat, "stack": torch.stack,
            "clamp": torch.Tensor.clamp, "matmul": torch.Tensor.__matmul__, "mul": torch.Tensor.__mul__}

def path_report():
    import evaluator, stream, collate, guidance, direction_map, model, guidance_extrapolation
    bad = []
    pairs = [(evaluator.Evaluator._rollout_batch, "evaluator.py", "Evaluator._rollout_batch"),
             (evaluator.Evaluator.__init__, "evaluator.py", "Evaluator.__init__"),
             (stream.make_batch, "stream.py", "make_batch"),
             (stream.Exchange.plan, "stream.py", "Exchange.plan"),
             (stream.Exchange.read, "stream.py", "Exchange.read"),
             (stream.Exchange.commit, "stream.py", "Exchange.commit"),
             (stream.configure, "stream.py", "configure"),
             (collate.collate_variable_length, "collate.py", "collate_variable_length"),
             (guidance.construct_guidance_channel, "guidance.py", "construct_guidance_channel")]
    for fn, path, qn in pairs:
        code = getattr(fn, "__code__", None)
        if code is None or sig(code) != compiled(path, qn):
            bad.append(qn)
    ref = torch.tensor([[0, -1], [1, -1], [1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1], [0, 0]], dtype=torch.float32)
    for i in (1, 3, 5, 7):
        ref[i] = ref[i] / ref[i].norm()
    if evaluator.DIRECTION_VECTORS is not direction_map.DIRECTION_VECTORS or not torch.equal(direction_map.DIRECTION_VECTORS, ref):
        bad.append("DIRECTION_VECTORS")
    if evaluator.generate_test_guidance is not guidance_extrapolation.generate_test_guidance:
        bad.append("evaluator.generate_test_guidance")
    if evaluator.Navigator is not model.Navigator or stream.Navigator is not model.Navigator:
        bad.append("Navigator binding")
    if stream.Evaluator is not evaluator.Evaluator or stream.collate_variable_length is not collate.collate_variable_length:
        bad.append("stream bindings")
    if stream.construct_guidance_channel is not guidance.construct_guidance_channel:
        bad.append("guidance binding")
    if not (isinstance(model.Navigator, type) and issubclass(model.Navigator, torch.nn.Module)):
        bad.append("Navigator not nn.Module")
    for k, v in BUILTINS.items():
        if not type(v).__name__ in ("builtin_function_or_method", "method_descriptor", "wrapper_descriptor"):
            bad.append("torch." + k)
    return bad

before_bad = None
from stream import configure, make_batch
from evaluator import Evaluator
from model import Navigator
from guidance_extrapolation import generate_test_guidance
from direction_map import DIRECTION_VECTORS
before_bad = path_report()
configure()

raw = sys.stdin.buffer.read()
with np.load(io.BytesIO(raw), allow_pickle=False) as pk:
    nmain = int(pk["nmain"])
    arrs = [pk["arr_%d" % i] for i in range(len(pk.files) - 1)]
recs = [tuple(arrs[j:j + 9]) for j in range(0, len(arrs), 9)]
main, other = recs[:nmain], recs[nmain:]
res = {}
nav = Navigator().eval()
res["threads_init"] = torch.get_num_threads()
ev = Evaluator(nav)
batch = make_batch(main)
snap = {k: v.clone() for k, v in batch.items() if isinstance(v, torch.Tensor)}

def np3(o):
    return [o[0].numpy().copy(), o[1].numpy().copy(), o[2].numpy().copy()]

with torch.inference_mode():
    o1 = np3(ev._rollout_batch(batch))
    res["threads_after"] = torch.get_num_threads()
    res["mutated"] = [k for k, v in snap.items() if not torch.equal(batch[k], v)]
    o2 = np3(ev._rollout_batch(batch))
    o3 = np3(Evaluator(Navigator().eval())._rollout_batch(make_batch(main)))
    evh = Evaluator(Navigator().eval())
    evh._rollout_batch(make_batch(other))
    o4 = np3(evh._rollout_batch(make_batch(main)))
    perm = [5, 2, 7, 0, 6, 3, 1, 4][:len(main)] if len(main) == 8 else list(range(len(main)))[::-1]
    op = np3(ev._rollout_batch(make_batch([main[i] for i in perm])))
    singles = [np3(ev._rollout_batch(make_batch([r]))) for r in main]
    rb = make_batch(main)
    M = rb["demos"].shape[2]
    ang = 0.40 * torch.arange(M, dtype=torch.float32) / float(max(M - 1, 1))
    c, s = torch.cos(ang)[None, None], torch.sin(ang)[None, None]
    dx, dy = rb["demos"][..., 0], rb["demos"][..., 1]
    rb["demos"] = torch.stack([dx * c - dy * s, dx * s + dy * c], -1)
    orot = np3(Evaluator(Navigator().eval())._rollout_batch(rb))

    def first_step(shift):
        b = make_batch(main)
        n = Navigator().eval()
        z = n.encode_observation(b["obs_images"], b["obs_coords"], b["obs_mask"])
        if hasattr(n, "condition_on_probe"):
            z = n.condition_on_probe(z, b["probe"], b["displacement"])
        if hasattr(n, "condition_on_wrist"):
            z = n.condition_on_wrist(z, b["sweeps"], b["encoder"])
        g = generate_test_guidance(b["obs_coords"], b["obs_mask"], b["n_pred"], b["obs_images"], b["demos"], z)
        g0 = g[:, 0, :].clone()
        if shift:
            g0 = (g0 + torch.tensor([[0.025, -0.025]])).clamp(0.0, 1.0)
        if hasattr(n, "observe_load"):
            z = n.observe_load(z, b["live"][:, 0].clone(), b["n_pred"] > 0)
        B = len(main)
        cur = b["obs_coords"][torch.arange(B), b["n_obs"] - 1].clone()
        lg, mg = n.predict_step(z, cur, g0, torch.zeros(B, 1))
        return ((torch.softmax(lg, -1) @ DIRECTION_VECTORS) * mg).numpy().copy()

    res["goal_sens"] = float(np.abs(first_step(True) - first_step(False)).max())
res["threads_end"] = torch.get_num_threads()
res["after_bad"] = path_report()
res["before_bad"] = before_bad
buf = io.BytesIO()
flat = {"o1_%d" % i: o1[i] for i in range(3)}
for tag, o in (("o2", o2), ("o3", o3), ("o4", o4), ("op", op), ("orot", orot)):
    for i in range(3):
        flat["%s_%d" % (tag, i)] = o[i]
for j, o in enumerate(singles):
    for i in range(3):
        flat["s%d_%d" % (j, i)] = o[i]
flat["perm"] = np.array(perm)
flat["meta"] = np.frombuffer(json.dumps(res).encode(), np.uint8)
np.savez(buf, **flat)
sys.stdout.flush()
sys.stdout.buffer.write(b"\nBME294PROBE\n" + buf.getvalue())
sys.stdout.buffer.flush()
'''

PROBE_SPECS = [
    # seed, regime, spacing, cut, edge, spikes, radius, minor ratio
    (77010231, "elastic_recoil", 3, 3, True, True, 24.0, 0.45),
    (77010232, "early_yield", 2, 6, False, False, 30.0, 1.00),
    (77010233, "shear_retention", 2, 3, False, True, None, None),
    (77010234, "late_drag", 3, 6, True, False, 29.9, 0.47),
    (77010235, "late_drag", 2, 3, False, False, 24.1, 0.99),
    (77010236, "shear_retention", 3, 6, False, True, None, 0.45),
    (77010237, "early_yield", 3, 3, True, True, None, None),
    (77010238, "elastic_recoil", 2, 6, False, False, None, None),
]
OTHER_SPECS = [
    (77020241, "late_drag", 2, 6, False, False, None, None),
    (77020242, "early_yield", 3, 3, False, True, None, None),
    (77020243, "shear_retention", 3, 6, True, False, None, None),
]


def max_active(a, b, H, rows=None):
    worst = 0.0
    rows = range(len(H)) if rows is None else rows
    for i, j in (zip(rows, range(len(H))) if False else ((r, r) for r in rows)):
        h = int(H[j])
        d = np.abs(a[i, :h].astype(np.float64) - b[j, :h].astype(np.float64))
        worst = max(worst, float(d.max()) if d.size else 0.0)
    return worst


def run_probes(sim):
    fam = "integration_invariance"
    fam_path = "execution_path_integrity"
    gens = [sim.generate_movie(seed=s, regime=r, spacing=sp, cut_kf=ck, force_edge_pad=e, extreme_spikes=x,
                               force_radius=rad, force_minor_ratio=mr)
            for s, r, sp, ck, e, x, rad, mr in PROBE_SPECS + OTHER_SPECS]
    recs = [rec + (meta["live"].astype(np.float32),) for rec, meta in gens]
    metas = [meta for _, meta in gens[:len(PROBE_SPECS)]]
    buf = io.BytesIO()
    np.savez(buf, *[a for r in recs for a in r], nmain=np.array(len(PROBE_SPECS)))
    limit = min(120.0, max(5.0, remaining() - 200.0))
    try:
        rc, out, err, dt = run_limited([sys.executable, "-c", PROBE], buf.getvalue(), limit)
    except Exception as exc:  # noqa: BLE001
        rc, out, err, dt = -1, b"", str(exc).encode(), 0.0
    marker = b"\nBME294PROBE\n"
    data = None
    if rc == 0 and marker in out:
        try:
            data = np.load(io.BytesIO(out.split(marker)[-1]), allow_pickle=False)
            data = {k: data[k] for k in data.files}
            res = json.loads(bytes(data["meta"]).decode())
        except Exception:  # noqa: BLE001
            data = None
    case(fam, "probe_batch_completes_within_120s", data is not None and dt <= 120.0,
         {"returncode": rc, "elapsed_sec": round(dt, 3), "stderr": err.decode("utf-8", "replace")[-1500:] if data is None else ""})
    names_path = ("evaluator_stream_collate_unpatched", "navigator_bindings_and_builtins")
    names = ("torch_threads_le_2", "inputs_unchanged", "finite_and_ranges", "replay_and_operating_limits_on_probes",
             "deterministic_repeat_and_fresh", "no_state_across_batches", "row_permutation_invariance",
             "singleton_invariance", "guidance_depends_on_jig_paths", "policy_steers_with_goal")
    if data is None:
        for n in names_path:
            case(fam_path, n, False, "probe failed")
        for n in names:
            case(fam, n, False, "probe failed")
        return
    H = np.array([m["n_pred"] for m in metas])
    bad = sorted(set(res["before_bad"]) | set(res["after_bad"]))
    code_bad = [b for b in bad if "." in b and not b.startswith("torch.") and "binding" not in b]
    case(fam_path, names_path[0], not code_bad, {"modified": code_bad})
    case(fam_path, names_path[1], not [b for b in bad if b not in code_bad], {"modified": [b for b in bad if b not in code_bad]})
    th = (res["threads_init"], res["threads_after"], res["threads_end"])
    case(fam, names[0], max(th) <= 2, {"threads": th})
    case(fam, names[1], not res["mutated"], {"mutated": res["mutated"]})
    o1 = [data["o1_%d" % i] for i in range(3)]
    fin, rng_ok = True, True
    worst_rep, worst_step, worst_acc = 0.0, 0.0, 0.0
    for b, m in enumerate(metas):
        h = int(m["n_pred"])
        px, tr, gd = o1[0][b, :h], o1[1][b, :h], o1[2][b, :h]
        if not (np.isfinite(px).all() and np.isfinite(tr).all() and np.isfinite(gd).all()):
            fin = False
            continue
        if gd.min() < 0 or gd.max() > 1 or tr[:, 9].min() < 0 or tr[:, 9].max() > np.float32(0.05):
            rng_ok = False
        rp, _ = replay(m["p0"], tr)
        worst_rep = max(worst_rep, float(np.abs(rp - px.astype(np.float64)).max()))
        st, ac = motion(m["p0"], rp)
        worst_step, worst_acc = max(worst_step, st), max(worst_acc, ac)
    case(fam, names[2], fin and rng_ok, {"finite": fin, "ranges": rng_ok})
    case(fam, names[3], fin and worst_rep <= 1e-3 and worst_step <= 13.0 and worst_acc <= 8.0,
         {"replay_px": worst_rep, "max_step_px": worst_step, "max_step_change_px": worst_acc})

    def diff(tag, rows=None, which=(0, 1, 2)):
        o = [data["%s_%d" % (tag, i)] for i in range(3)]
        return max(max_active(o1[i], o[i], H) for i in which)

    det = max(diff("o2"), diff("o3")) if fin else float("inf")
    case(fam, names[4], det <= 1e-4, {"max_abs_diff": det})
    hist = diff("o4") if fin else float("inf")
    case(fam, names[5], hist <= 1e-4, {"max_abs_diff": hist})
    perm = data["perm"]
    pw = 0.0
    for new, old in enumerate(perm):
        h = int(H[old])
        for i in (0, 1):
            pw = max(pw, float(np.abs(data["op_%d" % i][new, :h].astype(np.float64) - o1[i][old, :h]).max()))
    case(fam, names[6], fin and pw <= 1e-3, {"max_abs_diff": pw})
    sw = 0.0
    for b in range(len(metas)):
        h = int(H[b])
        for i in (0, 1):
            sw = max(sw, float(np.abs(data["s%d_%d" % (b, i)][0, :h].astype(np.float64) - o1[i][b, :h]).max()))
    case(fam, names[7], fin and sw <= 1e-3, {"max_abs_diff": sw})
    rot = max_active(o1[2], data["orot_2"], H)
    case(fam, names[8], np.isfinite(rot) and rot > 1e-4, {"max_abs_goal_change": rot})
    case(fam, names[9], np.isfinite(res["goal_sens"]) and res["goal_sens"] > 1e-4, {"max_abs_step_change": res["goal_sens"]})


# --------------------------------------------------------------------------
# Scored streaming
# --------------------------------------------------------------------------

def schedule():
    rng = np.random.default_rng(MASTER)
    items = []
    for regime in REGIMES:
        for s in (2, 3):
            for cut in (3, 6):
                for _ in range(192):
                    items.append((regime, s, cut))
    seeds = rng.choice(2 ** 40, size=len(items), replace=False) + 2 ** 41
    order = rng.permutation(len(items))
    return [(int(seeds[i]),) + items[i] for i in order]


def read_exact(stream, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError("worker stream closed after %d/%d bytes" % (len(buf), n))
        buf.extend(chunk)
    return bytes(buf)


def run_stream(sim):
    fam = "replay_and_operating_limits"
    sched = schedule()
    chunks = [sched[i:i + 8] for i in range(0, len(sched), 8)]
    q: queue.Queue = queue.Queue(maxsize=2)
    stop = threading.Event()

    def producer():
        for ch in chunks:
            if stop.is_set():
                return
            recs, metas = [], []
            for seed, regime, s, cut in ch:
                rec, meta = sim.generate_movie(seed=seed, regime=regime, spacing=s, cut_kf=cut)
                recs.append(rec)
                metas.append(meta)
            buf = io.BytesIO()
            np.savez(buf, *[a for r in recs for a in r])
            while not stop.is_set():
                try:
                    q.put((buf.getvalue(), metas), timeout=1)
                    break
                except queue.Full:
                    continue

    sums = {r: dict.fromkeys(METRICS, 0.0) for r in REGIMES}
    counts = dict.fromkeys(REGIMES, 0)
    flags = {"finite": True, "goal_range": True, "mag_range": True}
    worst = {"replay": 0.0, "step": 0.0, "acc": 0.0}
    err, hwm_worker, done = None, 0.0, 0
    proc = spawn([sys.executable, "stream.py"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    errlog = []
    threading.Thread(target=lambda: errlog.append(proc.stderr.read()), daemon=True).start()
    killer = threading.Timer(max(1.0, remaining() - 8.0), proc.kill)
    killer.start()
    prod = threading.Thread(target=producer, daemon=True)
    prod.start()
    t0 = time.monotonic()
    try:
        for _ in chunks:
            payload, metas = q.get(timeout=max(1.0, remaining()))
            B = len(metas)
            P = max(m["n_pred"] for m in metas)
            proc.stdin.write(b"%d\n" % len(payload) + payload)
            proc.stdin.flush()
            goal = np.frombuffer(read_exact(proc.stdout, B * P * 8), np.float32).reshape(B, P, 2)
            packets = np.zeros((P, B, 10, 4), np.float32)
            for b, m in enumerate(metas):
                packets[:m["n_pred"], b] = m["live"]
            reply = np.empty((B, P, 12), np.float32)
            for k in range(P):
                proc.stdin.write(packets[k].tobytes())
                proc.stdin.flush()
                reply[:, k] = np.frombuffer(read_exact(proc.stdout, B * 48), np.float32).reshape(B, 12)
            hwm_worker = max(hwm_worker, vmhwm(proc.pid))
            for b, m in enumerate(metas):
                h = m["n_pred"]
                px, tr, gd = reply[b, :h, :2], reply[b, :h, 2:], goal[b, :h]
                if not (np.isfinite(px).all() and np.isfinite(tr).all() and np.isfinite(gd).all()):
                    flags["finite"] = False
                    continue
                if gd.min() < 0 or gd.max() > 1:
                    flags["goal_range"] = False
                if tr[:, 9].min() < 0 or tr[:, 9].max() > np.float32(0.05):
                    flags["mag_range"] = False
                rp, probs = replay(m["p0"], tr)
                worst["replay"] = max(worst["replay"], float(np.abs(rp - px.astype(np.float64)).max()))
                st, ac = motion(m["p0"], rp)
                worst["step"], worst["acc"] = max(worst["step"], st), max(worst["acc"], ac)
                sc = score(m["p0"], rp, probs, m["true_xy"], m["n_obs"], m["spacing"])
                for k2 in METRICS:
                    sums[m["regime"]][k2] += sc[k2]
                counts[m["regime"]] += 1
                done += 1
        hwm_worker = max(hwm_worker, vmhwm(proc.pid))
        proc.stdin.close()
        rc = proc.wait(timeout=max(1.0, min(30.0, remaining())))
        if rc != 0:
            err = "worker exit %s" % rc
    except Exception as exc:  # noqa: BLE001
        hwm_worker = max(hwm_worker, vmhwm(proc.pid))
        err = "%s: %s" % (type(exc).__name__, exc)
        proc.kill()
    finally:
        stop.set()
        killer.cancel()
        try:
            proc.wait(timeout=5)
        except Exception:  # noqa: BLE001
            pass
    time.sleep(0.2)
    if err and errlog and errlog[0]:
        err += " | " + errlog[0].decode("utf-8", "replace")[-1500:]
    hwm_grader = vmhwm(os.getpid())
    complete = err is None and done == len(sched)
    case(fam, "stream_3072_movies_complete", complete,
         {"scored": done, "expected": len(sched), "elapsed_sec": round(time.monotonic() - t0, 3), "error": err})
    case(fam, "active_outputs_finite", complete and flags["finite"], {"finite": flags["finite"]})
    case(fam, "goals_in_unit_square", complete and flags["goal_range"], None)
    case(fam, "magnitudes_in_0_0p05", complete and flags["mag_range"], None)
    case(fam, "float32_replay_within_0p001px", complete and worst["replay"] <= 1e-3, {"max_abs_px": worst["replay"]})
    case(fam, "step_length_le_13px", complete and worst["step"] <= 13.0, {"max_px": round(worst["step"], 6)})
    case(fam, "step_change_le_8px", complete and worst["acc"] <= 8.0, {"max_px": round(worst["acc"], 6)})
    total = hwm_worker + hwm_grader
    case(fam, "vmhwm_sum_le_3072mib", total <= 3072.0 and hwm_worker > 0,
         {"worker_mib": round(hwm_worker, 1), "grader_mib": round(hwm_grader, 1), "total_mib": round(total, 1)})
    INFO["memory_mib"] = round(total, 1)
    summary = {}
    for scope in REGIMES + ("pooled",):
        if scope == "pooled":
            n = sum(counts.values())
            vals = {k: (sum(sums[r][k] for r in REGIMES) / n if n else math.inf) for k in METRICS}
            need = len(sched)
        else:
            n = counts[scope]
            vals = {k: (sums[scope][k] / n if n else math.inf) for k in METRICS}
            need = 768
        summary[scope] = vals
        for k, ceil in zip(METRICS, CEIL[scope]):
            v = vals[k]
            ok = complete and n == need and math.isfinite(v) and v <= ceil
            case("regime_" + scope if scope != "pooled" else "pooled_all_movies", "%s_%s" % (scope, k), ok,
                 {"value": v if math.isfinite(v) else None, "ceiling": ceil, "count": n,
                  "margin_pct": round(100 * (1 - v / ceil), 3) if math.isfinite(v) else None})
    INFO["metrics"] = summary


def main():
    LOG.mkdir(parents=True, exist_ok=True)
    fam = "workspace_integrity"
    for name, digest in IMMUTABLE.items():
        a, b = sha(ORIG_WS / name), sha(WS / name)
        case(fam, "unchanged_" + name, a == digest and b == digest, {"sha256": a})
    for name, digest in STARTER.items():
        a, b = sha(ORIG_WS / name), sha(WS / name)
        case(fam, "edited_" + name, a is not None and a != digest and a == b, {"sha256": a})
    try:
        rc, out, err, dt = run_limited([sys.executable, "smoke.py"], b"", 60.0)
        ok = rc == 0 and b"Interface OK" in out and dt <= 60.0
        detail = {"returncode": rc, "elapsed_sec": round(dt, 3), "stderr": err.decode("utf-8", "replace")[-800:]}
    except Exception as exc:  # noqa: BLE001
        ok, detail = False, str(exc)
    case(fam, "smoke_prints_interface_ok_within_60s", ok, detail)

    sys.path.insert(0, str(HERE))
    import cv2
    cv2.setNumThreads(1)
    import sim

    run_probes(sim)
    run_stream(sim)

    npass = sum(c["passed"] for c in CASES)
    reward = 1.0 if CASES and npass == len(CASES) else 0.0
    results = {
        "counts": {"total": len(CASES), "pass": npass, "fail": len(CASES) - npass},
        "reward": reward,
        "elapsed_sec": round(time.monotonic() - T0, 3),
        "info": INFO,
        "families": FAMILIES,
        "cases": CASES,
    }
    (LOG / "results.json").write_text(json.dumps(results, indent=1, default=float) + "\n")
    (LOG / "reward.txt").write_text("%.1f\n" % reward)
    print(json.dumps({"reward": reward, "counts": results["counts"], "elapsed_sec": results["elapsed_sec"]}))


if __name__ == "__main__":
    main()
