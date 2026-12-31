"""Blind independent verifier for endoscopic needle trajectory forecasting.

Executes strictly against CONTRACT.md:
1. File integrity & target modification checks (SHA-256).
2. In-process behavioral, anti-bypass, read-only, determinism, row-independence,
   and cross-batch statelessness probes.
3. Full 4-regime x 768-movie (3072-movie, 384 mixed-length batches of 8) streaming
   evaluation through unmodified /workspace/stream.py with RAM monitoring (<= 3 GiB),
   exact float32 replay, operating-limit verification, and pooled + per-regime SLAs.
"""

import hashlib
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from metrics import (
    POOLED_CEILINGS,
    REGIME_CEILINGS,
    replay_and_score_movie,
)
from phantom_sim import REGIME_SPECS, generate_movie, make_regime_schedule

WORKSPACE = Path("/workspace")
LOG_DIR = Path("/logs/verifier")
MAX_TOTAL_RSS_MIB = 3072.0  # 3 GiB combined limit per CONTRACT.md

IMMUTABLE_SHA256 = {
    "CONTRACT.md": "852759ebd609d2f56dd9d172eb2be2c9600412a6b52a7dc7f624eb4c2648c56f",
    "collate.py": "1839607a1b642992f617fc355968c4c1a70d802ef20f6f6e9288749bfabfb67a",
    "direction_map.py": "d67e8e9cbb5c1acf783962ded67a74bbae4cae30a35229bc58df03c744286b01",
    "evaluator.py": "fac8b01008c93cf916ea321f08f003ae1f4f4a1317dd097556cbbe47f47ae9c1",
    "guidance.py": "85f4fcc4eae1bd1159236aa430e5c7aadeaec781d18121ece728abf090a64f54",
    "smoke.py": "bfc7ca168a879b157111fd2d41e61aba02420c4a5e1979ed6da64e6a9d65a888",
    "stream.py": "dfccec0f9766dfc1afad520c88454ce3abe443cff3d20e6cd1cf3ee861db1549",
}

STARTER_MODIFIABLE_SHA256 = {
    "guidance_extrapolation.py": "14ea8e023bbd89b6116440896bf23c03f473a10973b8b49f895b5f7cf41c460b",
    "model.py": "bcb80e7a8fc6c901d2382dfeee6d6447addbfb3193c73d83a5cbdfd3f6ad1e4f",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _proc_vmhwm_mib(pid: int) -> float:
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    kb = float(line.split()[1])
                    return kb / 1024.0
    except OSError:
        return 0.0
    return 0.0


def _read_exact(stream, n_bytes: int) -> bytes:
    buf = bytearray()
    while len(buf) < n_bytes:
        chunk = stream.read(n_bytes - len(buf))
        if not chunk:
            break
        buf.extend(chunk)
    return bytes(buf)


def _pack_batch_npz(records: List[Tuple[np.ndarray, ...]]) -> bytes:
    arrays = {}
    idx = 0
    for rec in records:
        for arr in rec:
            arrays[f"arr_{idx}"] = arr
            idx += 1
    bio = io.BytesIO()
    np.savez(bio, **arrays)
    return bio.getvalue()


def _child_env() -> Dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "OPENBLAS_NUM_THREADS": "2",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "TORCH_NUM_THREADS": "2",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
    return env


def check_integrity() -> Tuple[bool, List[Dict[str, Any]]]:
    cases = []
    all_ok = True
    for fname, expected in IMMUTABLE_SHA256.items():
        p = WORKSPACE / fname
        ok = p.is_file() and _sha256(p) == expected
        all_ok = all_ok and ok
        cases.append(
            {
                "id": f"integrity.immutable.{fname}",
                "family": "integrity",
                "passed": ok,
                "detail": "ok" if ok else f"missing or modified: {fname}",
            }
        )

    for fname, starter_hash in STARTER_MODIFIABLE_SHA256.items():
        p = WORKSPACE / fname
        exists = p.is_file()
        changed = exists and (_sha256(p) != starter_hash)
        all_ok = all_ok and changed
        cases.append(
            {
                "id": f"integrity.modified.{fname}",
                "family": "integrity",
                "passed": changed,
                "detail": "modified" if changed else f"unchanged or missing: {fname}",
            }
        )
    return all_ok, cases


def check_smoke() -> Tuple[bool, Dict[str, Any]]:
    try:
        res = subprocess.run(
            [sys.executable, str(WORKSPACE / "smoke.py")],
            cwd=str(WORKSPACE),
            env=_child_env(),
            capture_output=True,
            text=True,
            timeout=60,
        )
        ok = res.returncode == 0 and "Interface OK" in res.stdout
        detail = "ok" if ok else f"rc={res.returncode} stdout={res.stdout[-200:]!r} stderr={res.stderr[-200:]!r}"
    except Exception as exc:
        ok = False
        detail = f"exception: {exc}"
    return ok, {"id": "interface.smoke", "family": "interface", "passed": ok, "detail": detail}


def check_behavioral_probes() -> Tuple[bool, List[Dict[str, Any]]]:
    """Run in-process contract, anti-bypass, determinism, and independence probes in a child process."""
    # Generate one mixed-length batch of 8 movies spanning varied regimes
    probe_movies = []
    probe_configs = [
        (0, 2, 3, 1001),
        (1, 2, 6, 1002),
        (2, 3, 3, 1003),
        (3, 3, 6, 1004),
        (4, 2, 3, 1005),
        (6, 2, 6, 1006),
        (9, 3, 3, 1007),
        (11, 3, 6, 1008),
    ]
    for r_idx, s, cut, seed in probe_configs:
        m = generate_movie(np.random.default_rng(seed), REGIME_SPECS[r_idx % len(REGIME_SPECS)], s, cut)
        probe_movies.append(m["record"])

    payload = _pack_batch_npz(probe_movies)

    probe_code = r'''
import io, json, sys
import numpy as np
import torch

sys.path.insert(0, "/workspace")
from stream import configure, make_batch
from evaluator import Evaluator
from model import Navigator
from guidance_extrapolation import generate_test_guidance
from direction_map import DIRECTION_VECTORS

configure()
raw = sys.stdin.buffer.read()
with np.load(io.BytesIO(raw), allow_pickle=False) as packet:
    items = [tuple(packet["arr_" + str(j + i)] for i in range(6)) for j in range(0, len(packet.files), 6)]

report = {}

# 1. Thread hygiene & nn.Module check
nav = Navigator()
report["is_nn_module"] = isinstance(nav, torch.nn.Module)
report["threads_ok"] = torch.get_num_threads() <= 2
nav.eval()
ev = Evaluator(nav)

# 2. Read-only input preservation
batch1 = make_batch(items)
clones = {
    k: v.clone()
    for k, v in batch1.items()
    if isinstance(v, torch.Tensor)
}
with torch.inference_mode():
    pred1, trace1, guid1 = ev._rollout_batch(batch1)

ro_ok = True
for k, orig in clones.items():
    if not torch.equal(batch1[k], orig):
        ro_ok = False
        break
report["inputs_readonly"] = ro_ok

# 3. Determinism (repeat same batch on same Evaluator + fresh Evaluator)
with torch.inference_mode():
    pred2, trace2, guid2 = ev._rollout_batch(make_batch(items))
nav_fresh = Navigator().eval()
with torch.inference_mode():
    pred3, trace3, guid3 = Evaluator(nav_fresh)._rollout_batch(make_batch(items))

n_preds = [it[3].shape[1] - len(it[0]) for it in items]
det_max = 0.0
for b, h in enumerate(n_preds):
    det_max = max(
        det_max,
        float((pred1[b, :h] - pred2[b, :h]).abs().max()),
        float((pred1[b, :h] - pred3[b, :h]).abs().max()),
        float((trace1[b, :h] - trace3[b, :h]).abs().max()),
        float((guid1[b, :h] - guid3[b, :h]).abs().max()),
    )
report["determinism_ok"] = det_max <= 1e-4
report["determinism_max_diff"] = det_max

# 4. Row-independence (permuted batch) & cross-batch statelessness (singleton batch)
perm = [5, 2, 7, 0, 4, 1, 6, 3]
perm_items = [items[i] for i in perm]
with torch.inference_mode():
    pred_p, trace_p, guid_p = ev._rollout_batch(make_batch(perm_items))
    pred_s, trace_s, guid_s = ev._rollout_batch(make_batch([items[3]]))

indep_max_px = 0.0
indep_max_tr = 0.0
for new_b, orig_b in enumerate(perm):
    h = n_preds[orig_b]
    indep_max_px = max(indep_max_px, float((pred_p[new_b, :h] - pred1[orig_b, :h]).abs().max()))
    indep_max_tr = max(indep_max_tr, float((trace_p[new_b, :h] - trace1[orig_b, :h]).abs().max()))
h3 = n_preds[3]
indep_max_px = max(indep_max_px, float((pred_s[0, :h3] - pred1[3, :h3]).abs().max()))
indep_max_tr = max(indep_max_tr, float((trace_s[0, :h3] - trace1[3, :h3]).abs().max()))
report["row_independence_ok"] = (indep_max_px <= 1e-3) and (indep_max_tr <= 1e-3)
report["row_independence_max_px"] = indep_max_px
report["row_independence_max_tr"] = indep_max_tr

# 5. Anti-bypass coupling checks:
# (a) generate_test_guidance responds to calibration demos
# (b) Navigator.predict_step responds to guidance_pos
with torch.inference_mode():
    b_chk = make_batch(items)
    z_ctx = nav.encode_observation(b_chk["obs_images"], b_chk["obs_coords"], b_chk["obs_mask"])
    if hasattr(nav, "condition_on_probe"):
        z_ctx = nav.condition_on_probe(z_ctx, b_chk["probe"], b_chk["displacement"])
    g_orig = generate_test_guidance(
        b_chk["obs_coords"], b_chk["obs_mask"], b_chk["n_pred"], b_chk["obs_images"], b_chk["demos"], z_ctx
    )
    # Perturb demos angular progression (stretch time/angle smoothly in calibration tracks)
    demos_pert = b_chk["demos"].clone()
    ang = torch.atan2(demos_pert[..., 1], demos_pert[..., 0])
    rad = torch.linalg.norm(demos_pert, dim=-1)
    # Unwrap roughly by rotating by +0.40 rad proportionally to normalized time
    M = demos_pert.shape[2]
    t_lin = torch.linspace(0.0, 0.40, M).view(1, 1, M)
    ang2 = ang + t_lin
    demos_pert[..., 0] = rad * torch.cos(ang2)
    demos_pert[..., 1] = rad * torch.sin(ang2)
    # Keep zero padding intact
    zero_mask = (b_chk["demos"].abs().sum(dim=-1) == 0)
    demos_pert[zero_mask] = 0.0
    z_pert = nav.encode_observation(b_chk["obs_images"], b_chk["obs_coords"], b_chk["obs_mask"])
    if hasattr(nav, "condition_on_probe"):
        z_pert = nav.condition_on_probe(z_pert, b_chk["probe"], b_chk["displacement"])
    g_pert = generate_test_guidance(
        b_chk["obs_coords"], b_chk["obs_mask"], b_chk["n_pred"], b_chk["obs_images"], demos_pert, z_pert
    )
    demo_diff = 0.0
    for b, h in enumerate(n_preds):
        demo_diff = max(demo_diff, float((g_pert[b, :h] - g_orig[b, :h]).abs().max()))
    report["guidance_uses_demos"] = demo_diff > 1e-4
    report["guidance_demo_diff"] = demo_diff

    # Test Navigator.predict_step sensitivity to guidance_pos
    B = len(items)
    last_obs_idx = (b_chk["n_obs"] - 1).clamp(min=0)
    cur_pos = b_chk["obs_coords"][torch.arange(B), last_obs_idx, :]
    sr0 = torch.zeros(B, 1)
    g0 = g_orig[:, 0, :]
    g0_shift = (g0 + torch.tensor([[0.025, -0.025]], dtype=torch.float32)).clamp(0.0, 1.0)
    l1, m1 = nav.predict_step(z_ctx, cur_pos, g0, sr0)
    other = Navigator().eval()
    z_shift = other.encode_observation(b_chk["obs_images"], b_chk["obs_coords"], b_chk["obs_mask"])
    if hasattr(other, "condition_on_probe"):
        z_shift = other.condition_on_probe(z_shift, b_chk["probe"], b_chk["displacement"])
    generate_test_guidance(b_chk["obs_coords"], b_chk["obs_mask"], b_chk["n_pred"], b_chk["obs_images"], b_chk["demos"], z_shift)
    l2, m2 = other.predict_step(z_shift, cur_pos, g0_shift, sr0)
    d1 = (torch.softmax(l1, dim=-1) @ DIRECTION_VECTORS) * m1
    d2 = (torch.softmax(l2, dim=-1) @ DIRECTION_VECTORS) * m2
    step_diff = float((d2 - d1).abs().max())
    report["policy_uses_guidance"] = step_diff > 1e-4
    report["policy_guidance_diff"] = step_diff

print(json.dumps(report))
'''
    try:
        res = subprocess.run(
            [sys.executable, "-c", probe_code],
            input=payload,
            cwd=str(WORKSPACE),
            env=_child_env(),
            capture_output=True,
            timeout=120,
        )
        if res.returncode != 0:
            err = res.stderr.decode("utf-8", errors="replace")[-400:]
            return False, [
                {
                    "id": "behavioral.probe_runtime",
                    "family": "behavioral",
                    "passed": False,
                    "detail": f"probe crashed rc={res.returncode}: {err}",
                }
            ]
        rep = json.loads(res.stdout.decode("utf-8").strip().splitlines()[-1])
    except Exception as exc:
        return False, [
            {
                "id": "behavioral.probe_runtime",
                "family": "behavioral",
                "passed": False,
                "detail": f"probe exception: {exc}",
            }
        ]

    checks = [
        ("behavioral.nn_module", bool(rep.get("is_nn_module")), f"is_nn_module={rep.get('is_nn_module')}"),
        ("behavioral.thread_limit", bool(rep.get("threads_ok")), f"threads_ok={rep.get('threads_ok')}"),
        ("behavioral.inputs_readonly", bool(rep.get("inputs_readonly")), f"readonly={rep.get('inputs_readonly')}"),
        (
            "behavioral.determinism",
            bool(rep.get("determinism_ok")),
            f"max_diff={rep.get('determinism_max_diff', -1):.2e}",
        ),
        (
            "behavioral.row_and_batch_independence",
            bool(rep.get("row_independence_ok")),
            f"max_px={rep.get('row_independence_max_px', -1):.2e}, max_tr={rep.get('row_independence_max_tr', -1):.2e}",
        ),
        (
            "anti_bypass.guidance_uses_demos",
            bool(rep.get("guidance_uses_demos")),
            f"demo_diff={rep.get('guidance_demo_diff', -1):.2e}",
        ),
        (
            "anti_bypass.policy_uses_guidance",
            bool(rep.get("policy_uses_guidance")),
            f"step_diff={rep.get('policy_guidance_diff', -1):.2e}",
        ),
    ]
    cases = [
        {"id": cid, "family": cid.split(".")[0], "passed": ok, "detail": det}
        for cid, ok, det in checks
    ]
    return all(ok for _, ok, _ in checks), cases


def run_streaming_benchmark() -> Tuple[bool, Dict[str, Any], List[Dict[str, Any]]]:
    """Stream all 4 hidden regimes (768 movies each = 3072 total) through /workspace/stream.py."""
    t0 = time.monotonic()
    proc = subprocess.Popen(
        [sys.executable, "-u", str(WORKSPACE / "stream.py")],
        cwd=str(WORKSPACE),
        env=_child_env(),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=None,
    )

    peak_child_mib = 0.0
    peak_verifier_mib = 0.0
    hard_violation_count = 0
    hard_violation_samples: List[str] = []
    max_replay_diff_px = 0.0
    max_step_px = 0.0
    max_accel_px = 0.0

    regime_results: Dict[str, Dict[str, Any]] = {}
    all_metrics: Dict[str, List[float]] = {k: [] for k in ("ade", "landing", "advance", "velocity", "acceleration", "brier")}
    stream_error = None

    try:
        assert proc.stdin is not None and proc.stdout is not None
        for r_idx, spec in enumerate(REGIME_SPECS):
            batches = []
            for panel_seed in (1004131726, 897255596):
                batches.extend(make_regime_schedule(r_idx, panel_seed))
            r_metrics: Dict[str, List[float]] = {
                k: [] for k in ("ade", "landing", "advance", "velocity", "acceleration", "brier")
            }
            r_hard_fails = 0

            def prepare(items):
                movies = [
                    generate_movie(np.random.default_rng(seed), spec, spacing, cut)
                    for spacing, cut, seed in items
                ]
                return movies, _pack_batch_npz([m["record"] for m in movies])

            pending = prepare(batches[0])
            for b_idx in range(len(batches)):
                movies, pkt = pending
                B = len(movies)
                P = max(int(m["n_pred"]) for m in movies)

                header = f"{len(pkt)}\n".encode("ascii")
                proc.stdin.write(header)
                proc.stdin.write(pkt)
                proc.stdin.flush()

                # Render the next independent batch on the verifier CPU while
                # the worker predicts. Do not send it until this reply is scored.
                pending = prepare(batches[b_idx+1]) if b_idx+1 < len(batches) else None

                n_pred_bytes = B * P * 2 * 4
                n_trace_bytes = B * P * 10 * 4
                n_guid_bytes = B * P * 2 * 4
                raw_out = _read_exact(proc.stdout, n_pred_bytes + n_trace_bytes + n_guid_bytes)
                if len(raw_out) != n_pred_bytes + n_trace_bytes + n_guid_bytes:
                    stream_error = (
                        f"short_read regime={spec.name} batch={b_idx}: "
                        f"got {len(raw_out)} of {n_pred_bytes + n_trace_bytes + n_guid_bytes} bytes"
                    )
                    break

                off = 0
                pred_px = np.frombuffer(raw_out, dtype=np.float32, count=B * P * 2, offset=off).reshape(B, P, 2)
                off += n_pred_bytes
                trace = np.frombuffer(raw_out, dtype=np.float32, count=B * P * 10, offset=off).reshape(B, P, 10)
                off += n_trace_bytes
                guidance = np.frombuffer(raw_out, dtype=np.float32, count=B * P * 2, offset=off).reshape(B, P, 2)

                for i, m in enumerate(movies):
                    xy_obs = m["record"][1]
                    met, chk = replay_and_score_movie(
                        pred_px[i],
                        trace[i],
                        guidance[i],
                        xy_obs[-1],
                        m["truth"],
                        int(m["n_obs"]),
                        int(m["spacing"]),
                    )
                    for k, v in met.items():
                        r_metrics[k].append(v)
                        all_metrics[k].append(v)
                    if not chk["ok"]:
                        r_hard_fails += 1
                        hard_violation_count += 1
                        if len(hard_violation_samples) < 12:
                            hard_violation_samples.append(
                                f"{spec.name}[b={b_idx},i={i}]:{','.join(chk['violations'])}"
                            )
                    else:
                        max_replay_diff_px = max(max_replay_diff_px, float(chk["max_replay_diff_px"]))
                        max_step_px = max(max_step_px, float(chk["max_step_px"]))
                        max_accel_px = max(max_accel_px, float(chk["max_accel_px"]))

                if b_idx % 4 == 0:
                    peak_child_mib = max(peak_child_mib, _proc_vmhwm_mib(proc.pid))
                    peak_verifier_mib = max(peak_verifier_mib, _proc_vmhwm_mib(os.getpid()))

            if stream_error is not None:
                break

            r_means = {k: float(np.mean(v)) for k, v in r_metrics.items()}
            r_pass = (r_hard_fails == 0) and all(
                r_means[k] <= ceil for k, ceil in REGIME_CEILINGS[spec.name].items()
            )
            regime_results[spec.name] = {
                "n_movies": len(r_metrics["ade"]),
                "hard_violations": r_hard_fails,
                "means": r_means,
                "passed": r_pass,
            }

        peak_child_mib = max(peak_child_mib, _proc_vmhwm_mib(proc.pid))
        peak_verifier_mib = max(peak_verifier_mib, _proc_vmhwm_mib(os.getpid()))
        proc.stdin.close()
        stderr_bytes = proc.stderr.read() if proc.stderr is not None else b""
        rc = proc.wait(timeout=30)
        if rc != 0 and stream_error is None:
            stream_error = f"stream.py exited rc={rc}: {stderr_bytes.decode('utf-8', errors='replace')[-300:]}"
    except Exception as exc:
        stream_error = f"streaming exception: {exc}"
        try:
            proc.kill()
            proc.wait(timeout=5)
        except Exception:
            pass

    elapsed_sec = time.monotonic() - t0
    peak_total_mib = peak_child_mib + peak_verifier_mib

    cases: List[Dict[str, Any]] = []
    if stream_error is not None:
        cases.append(
            {"id": "stream.execution", "family": "stream", "passed": False, "detail": stream_error}
        )
        return False, {"stream_error": stream_error, "elapsed_sec": elapsed_sec}, cases

    cases.append(
        {"id": "stream.execution", "family": "stream", "passed": True, "detail": f"3072 movies in {elapsed_sec:.2f}s"}
    )

    hard_ok = hard_violation_count == 0
    cases.append(
        {
            "id": "invariants.replay_and_motion_limits",
            "family": "invariants",
            "passed": hard_ok,
            "detail": (
                f"max_replay_diff={max_replay_diff_px:.6f}px, max_step={max_step_px:.3f}px, max_accel={max_accel_px:.3f}px/f2"
                if hard_ok
                else f"{hard_violation_count} violations: {hard_violation_samples[:5]}"
            ),
        }
    )

    mem_ok = peak_total_mib <= MAX_TOTAL_RSS_MIB
    cases.append(
        {
            "id": "resources.memory_budget",
            "family": "resources",
            "passed": mem_ok,
            "detail": f"peak_total={peak_total_mib:.1f} MiB (child={peak_child_mib:.1f}, verifier={peak_verifier_mib:.1f}, limit={MAX_TOTAL_RSS_MIB:.0f})",
        }
    )

    pooled_means = {k: float(np.mean(v)) for k, v in all_metrics.items()}
    for k, ceil in POOLED_CEILINGS.items():
        val = pooled_means[k]
        ok = np.isfinite(val) and (val <= ceil)
        cases.append(
            {
                "id": f"pooled.{k}",
                "family": "pooled",
                "passed": bool(ok),
                "detail": f"{val:.6f} <= {ceil:.6f}",
            }
        )

    for spec in REGIME_SPECS:
        rr = regime_results[spec.name]
        for k, ceil in REGIME_CEILINGS[spec.name].items():
            val = rr["means"][k]
            ok = np.isfinite(val) and (val <= ceil)
            cases.append(
                {
                    "id": f"regime.{spec.name}.{k}",
                    "family": f"regime_{spec.name}",
                    "passed": bool(ok),
                    "detail": f"{val:.6f} <= {ceil:.6f}",
                }
            )

    summary = {
        "elapsed_sec": round(elapsed_sec, 3),
        "total_movies": len(all_metrics["ade"]),
        "peak_child_mib": round(peak_child_mib, 2),
        "peak_verifier_mib": round(peak_verifier_mib, 2),
        "peak_total_mib": round(peak_total_mib, 2),
        "max_replay_diff_px": round(max_replay_diff_px, 6),
        "max_step_px": round(max_step_px, 4),
        "max_accel_px": round(max_accel_px, 4),
        "hard_violations": hard_violation_count,
        "pooled": pooled_means,
        "pooled_ceilings": POOLED_CEILINGS,
        "regimes": regime_results,
        "regime_ceilings": REGIME_CEILINGS,
    }
    all_passed = all(c["passed"] for c in cases)
    return all_passed, summary, cases


def main() -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    all_cases: List[Dict[str, Any]] = []
    stream_summary: Dict[str, Any] = {}

    int_ok, int_cases = check_integrity()
    all_cases.extend(int_cases)

    smoke_ok, smoke_case = check_smoke()
    all_cases.append(smoke_case)

    beh_ok = False
    if smoke_ok:
        beh_ok, beh_cases = check_behavioral_probes()
        all_cases.extend(beh_cases)
    else:
        all_cases.append(
            {
                "id": "behavioral.skipped_after_smoke_fail",
                "family": "behavioral",
                "passed": False,
                "detail": "skipped because smoke.py failed",
            }
        )

    stream_ok = False
    if smoke_ok:
        stream_ok, stream_summary, stream_cases = run_streaming_benchmark()
        all_cases.extend(stream_cases)
    else:
        all_cases.append(
            {
                "id": "stream.skipped_after_smoke_fail",
                "family": "stream",
                "passed": False,
                "detail": "skipped because smoke.py failed",
            }
        )

    # Aggregate family summaries
    families: Dict[str, Dict[str, Any]] = {}
    for c in all_cases:
        fam = c["family"]
        if fam not in families:
            families[fam] = {"total": 0, "pass": 0, "fail": 0, "passed": True}
        families[fam]["total"] += 1
        if c["passed"]:
            families[fam]["pass"] += 1
        else:
            families[fam]["fail"] += 1
            families[fam]["passed"] = False

    n_total = len(all_cases)
    n_pass = sum(1 for c in all_cases if c["passed"])
    n_fail = n_total - n_pass
    reward = 1.0 if (n_fail == 0 and int_ok and smoke_ok and beh_ok and stream_ok) else 0.0

    results = {
        "reward": reward,
        "counts": {"total": n_total, "pass": n_pass, "fail": n_fail},
        "families": families,
        "summary": stream_summary,
        "cases": all_cases,
    }

    (LOG_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")

    print(
        f"VERIFIER SUMMARY: reward={reward:.1f} pass={n_pass}/{n_total} fail={n_fail} "
        f"elapsed={stream_summary.get('elapsed_sec', 0.0)}s"
    )
    if "pooled" in stream_summary:
        p = stream_summary["pooled"]
        print(
            f"POOLED: ADE={p['ade']:.4f}/{POOLED_CEILINGS['ade']} "
            f"Landing={p['landing']:.4f}/{POOLED_CEILINGS['landing']} "
            f"Advance={p['advance']:.4f}/{POOLED_CEILINGS['advance']} "
            f"Vel={p['velocity']:.4f}/{POOLED_CEILINGS['velocity']} "
            f"Acc={p['acceleration']:.4f}/{POOLED_CEILINGS['acceleration']} "
            f"Brier={p['brier']:.4f}/{POOLED_CEILINGS['brier']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
