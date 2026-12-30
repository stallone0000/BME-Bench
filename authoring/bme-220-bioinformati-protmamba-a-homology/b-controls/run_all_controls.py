#!/usr/bin/env python3
"""Run >= 4 independent wrong controls against the frozen hidden verifier."""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys

TASK_DIR = pathlib.Path("/data/shared/benchmarks/bme-bench/tasks/bme-220-bioinformati-protmamba-a-homology")
CTRL_DIR = pathlib.Path("/data/shared/benchmarks/bme-bench/authoring/bme-220-bioinformati-protmamba-a-homology/b-controls")
IMAGE = "bmebench-b-bme-220-bioinformati-protmamba-a-homology:verify"

ENV_FIM_PREFIX = (TASK_DIR / "environment/core/fim.py").read_bytes()[:4239]
ENV_MOD_PREFIX = (TASK_DIR / "environment/core/modules.py").read_bytes()[:1898]

COMPLIANT_PACK_BODY = '''    """Return token IDs and original positions as contiguous int64 vectors."""
    from .utils import tokenizer
    raw_list = tokenizer(rows, concatenate=False)
    flat = np.concatenate([t.numpy() for t in raw_list]).astype(np.int64, copy=False)
    tuples = []
    windows = {}
    cur = 0
    for seq_t, sp in zip(raw_list, spans):
        L_tok = int(seq_t.shape[0])
        tuples.append((cur, cur + L_tok))
        windows[cur] = [(int(cur + 1 + a), int(cur + 1 + b)) for a, b in sp]
        cur += L_tok
    batch = SpanBatch(add_position_ids=True)
    batch.windows = windows
    out_ids, out_pos = batch.apply(flat.tolist(), tuples)
    return (
        np.ascontiguousarray(out_ids, dtype=np.int64),
        np.ascontiguousarray(out_pos, dtype=np.int64),
    )
'''

BYPASS_PACK_BODY = '''    """Bypass SpanBatch/tokenizer completely (Control 2)."""
    from .utils import AA_TO_ID
    ids, pos = [], []
    for row, sp in zip(rows, spans):
        cleaned = row.replace("-", "").upper()
        toks = [AA_TO_ID[c] for c in cleaned]
        body_i, body_p = [0], [0]
        app_i, app_p = [], []
        cur = 0
        for idx, (a, b) in enumerate(sp):
            m = 33 + idx
            body_i.extend(toks[cur:a]); body_p.extend(range(cur + 1, a + 1))
            body_i.append(m); body_p.append(a + 1)
            app_i.append(m); app_p.append(a + 1)
            app_i.extend(toks[a:b]); app_p.extend(range(a + 1, b + 1))
            cur = b
        body_i.extend(toks[cur:]); body_p.extend(range(cur + 1, len(toks) + 1))
        if sp:
            body_i.append(2); body_p.append(0)
        ids.extend(body_i); ids.extend(app_i)
        pos.extend(body_p); pos.extend(app_p)
    return np.ascontiguousarray(ids, dtype=np.int64), np.ascontiguousarray(pos, dtype=np.int64)
'''

def make_compress_body(mode: int, weights: tuple[float, float, float, float, float], bypass_cal: bool = False) -> str:
    wf, wi, ws, wm, wh = weights
    if bypass_cal:
        cal_code = '''    # Bypass core.modules.calibrate by recomputing locally!
    torch.manual_seed(key)
    rng = np.random.Generator(np.random.PCG64(key))
    emb = rng.standard_normal((38, 16))
    pos_emb = rng.standard_normal((1025, 16))
    z = np.concatenate([emb[ids], pos_emb[positions]], axis=-1)
    z[2:] += 0.23 * z[:-2].copy()
    z[1:] -= 0.41 * z[:-1].copy()
    h = (z @ (rng.standard_normal((32, LANES * 8)) / 6)).reshape(-1, LANES, 8)
    x = 6.9 * np.tanh(h[..., :1])
    a = np.exp(-np.exp(0.65 * np.tanh(h[..., 1:2])) * [0.24, 0.045, 0.007])
    b = h[..., 2:5]; c = h[..., 5:]
    for v in (b, c):
        v /= np.maximum(1.e-10, np.linalg.norm(v, axis=-1, keepdims=True))
    cal = np.ascontiguousarray(np.concatenate([x, a, b, c], axis=-1), dtype=np.float64)'''
    else:
        cal_code = '''    cal = np.ascontiguousarray(calibrate(ids, positions, key), dtype=np.float64)'''

    return f'''    """Control compressor mode={mode} bypass={bypass_cal}."""
    import ctypes, os
    lib = ctypes.CDLL("/workspace/libctrl.so")
    lib.compress_control.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_void_p,
    ]
{cal_code}
    N = int(ids.shape[0])
    moved_mask = np.zeros(N, dtype=np.uint8)
    handoff_mask = np.zeros(N, dtype=np.uint8)
    in_app = False
    for t in range(N):
        tok = int(ids[t])
        if tok == 0:
            if t > 0:
                handoff_mask[t - 1] = 1
            in_app = False
        elif tok == 2:
            in_app = True
        elif in_app and 4 <= tok <= 28:
            moved_mask[t - 1] = 1
    handoff_mask[N - 1] = 1

    n_tiles = (N + 31) // 32
    out = bytearray(n_tiles * LANES * 19)
    out_arr = np.frombuffer(out, dtype=np.uint8)
    lib.compress_control(
        cal.ctypes.data, moved_mask.ctypes.data, handoff_mask.ctypes.data,
        N, {mode},
        {wf}, {wi}, {ws}, {wm}, {wh},
        out_arr.ctypes.data,
    )
    return bytes(out)
'''

CONTROLS = [
    ("ctrl1_nop", None, None),
    ("ctrl2_standalone_bypass", BYPASS_PACK_BODY, make_compress_body(2, (1.0, 1.5, 2.5, 8.0, 18.0), bypass_cal=True)),
    ("ctrl3_decoupled_static", COMPLIANT_PACK_BODY, make_compress_body(0, (1.0, 1.0, 1.0, 0.0, 0.0), bypass_cal=False)),
    ("ctrl4a_strong_myopic_ef", COMPLIANT_PACK_BODY, make_compress_body(1, (1.0, 1.8, 3.0, 10.0, 22.0), bypass_cal=False)),
    ("ctrl4b_strong_lqr_riccati", COMPLIANT_PACK_BODY, make_compress_body(2, (1.0, 1.5, 2.2, 8.0, 20.0), bypass_cal=False)),
]


def run_control(name: str, pack_body: str | None, comp_body: str | None) -> dict:
    stage = CTRL_DIR / f"stage_{name}"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    # Copy starter environment files
    shutil.copytree(TASK_DIR / "environment/core", stage / "core")
    shutil.copy2(TASK_DIR / "environment/smoke.py", stage / "smoke.py")
    shutil.copy2(TASK_DIR / "environment/CONTRACT.md", stage / "CONTRACT.md")
    shutil.copy2(TASK_DIR / "environment/LICENSE", stage / "LICENSE")
    shutil.copy2(CTRL_DIR / "ctrl_kernels.cpp", stage / "ctrl_kernels.cpp")

    if pack_body is not None:
        (stage / "core/fim.py").write_bytes(ENV_FIM_PREFIX + pack_body.encode("utf-8"))
    if comp_body is not None:
        (stage / "core/modules.py").write_bytes(ENV_MOD_PREFIX + comp_body.encode("utf-8"))

    logs_dir = stage / "logs"
    logs_dir.mkdir()

    build_cmd = "g++ -O3 -shared -fPIC /workspace/ctrl_kernels.cpp -o /workspace/libctrl.so && " if comp_body is not None else ""
    cmd = [
        "docker", "run", "--rm", "--cpus=2",
        "-e", "OPENBLAS_NUM_THREADS=2",
        "-e", "OMP_NUM_THREADS=2",
        "-e", "MKL_NUM_THREADS=2",
        "-e", "TORCH_NUM_THREADS=2",
        "-v", f"{stage}:/workspace",
        "-v", f"{TASK_DIR / 'tests'}:/tests:ro",
        "-v", f"{logs_dir}:/logs/verifier",
        IMAGE,
        "bash", "-c", f"{build_cmd}/tests/test.sh",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"[{name}] docker rc={proc.returncode}\nSTDERR:\n{proc.stderr}", file=sys.stderr)

    reward = float((logs_dir / "reward.txt").read_text().strip())
    results = json.loads((logs_dir / "results.json").read_text())
    (CTRL_DIR / f"{name}_results.json").write_text(json.dumps(results, indent=2) + "\n")
    shutil.rmtree(stage)
    return {"name": name, "reward": reward, "results": results}


def main():
    summary = []
    for name, pb, cb in CONTROLS:
        print(f"=== Running {name} ===", flush=True)
        out = run_control(name, pb, cb)
        res = out["results"]
        counts = res["counts"]
        means = res.get("suite_metrics", {}).get("means", {})
        max_e = res.get("suite_metrics", {}).get("max_abs_E_overall", None)
        print(
            f"  reward={out['reward']:.1f} pass={counts['pass']}/{counts['total']} "
            f"wall={res['resources']['wall_sec']}s max|E|={max_e} means={means}",
            flush=True,
        )
        # Print failed families
        failed_fams = {k: v for k, v in res["families"].items() if v["fail"] > 0}
        print(f"  failed_families={failed_fams}", flush=True)
        summary.append({
            "name": name,
            "reward": out["reward"],
            "counts": counts,
            "failed_families": failed_fams,
            "means": means,
            "max_abs_E_overall": max_e,
            "wall_sec": res["resources"]["wall_sec"],
        })
    (CTRL_DIR / "controls_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
