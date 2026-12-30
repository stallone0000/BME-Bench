#!/usr/bin/env python3
"""Run 6 independent Role B discrimination controls against the frozen hidden verifier."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-220-bioinformati-protmamba-a-homology")
ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"
CTRL_DIR = Path("/data/shared/benchmarks/bme-bench/authoring/bme-220-bioinformati-protmamba-a-homology/b-controls/r1")
IMAGE = "bmebench-b-bme-220-bioinformati-protmamba-a-homology:verify"

COMPLIANT_PACK_BODY = '''
    from .utils import tokenizer
    raw = tokenizer(rows, concatenate=True).numpy()[0]
    starts = np.flatnonzero(raw == 0).tolist()
    stops = starts[1:] + [len(raw)]
    batch = SpanBatch(add_position_ids=True)
    batch.windows = {
        s: [(s + 1 + a, s + 1 + b) for a, b in row_spans]
        for s, row_spans in zip(starts, spans)
    }
    out_ids, out_pos = batch.apply(raw, list(zip(starts, stops)))
    return np.ascontiguousarray(out_ids, dtype=np.int64), np.ascontiguousarray(out_pos, dtype=np.int64)
'''

BYPASS_PACK_BODY = '''
    aa = "LAGVSERTIDPKQNFYMHWCXBUZO"
    mp = {c: 4 + i for i, c in enumerate(aa)}
    ids_out, pos_out = [], []
    for row, sp in zip(rows, spans):
        cl = row.replace("-", "").upper()
        L = len(cl)
        rids = [mp[c] for c in cl]
        ids_out.append(0); pos_out.append(0)
        cur = 0
        for i, (a, b) in enumerate(sp):
            for r in range(cur, a):
                ids_out.append(rids[r]); pos_out.append(r + 1)
            ids_out.append(33 + i); pos_out.append(a + 1)
            cur = b
        for r in range(cur, L):
            ids_out.append(rids[r]); pos_out.append(r + 1)
        if sp:
            ids_out.append(2); pos_out.append(0)
            for i, (a, b) in enumerate(sp):
                ids_out.append(33 + i); pos_out.append(a + 1)
                for r in range(a, b):
                    ids_out.append(rids[r]); pos_out.append(r + 1)
    return np.ascontiguousarray(ids_out, dtype=np.int64), np.ascontiguousarray(pos_out, dtype=np.int64)
'''

ARCHIVE_ENCODE_HELPER = '''
def _pack_codes(codes, n):
    tiles = (n + 31) // 32
    q = np.zeros((tiles * 32, LANES), dtype=np.int8)
    q[:n] = codes
    q = q.reshape(tiles, 32, LANES).transpose(0, 2, 1).reshape(-1, 32)
    base = (q // 2).astype(np.uint8) & 15
    dst = np.zeros((tiles * LANES, 19), dtype=np.uint8)
    dst[:, :16] = base[:, ::2] | (base[:, 1::2] << 4)
    for ti, row in enumerate(q):
        inds = np.flatnonzero(row & 1)
        word = len(inds)
        for j, k in enumerate(inds):
            word |= int(k) << (3 + 5 * j)
        dst[ti, 16] = word & 0xFF
        dst[ti, 17] = (word >> 8) & 0xFF
        dst[ti, 18] = (word >> 16) & 0xFF
    return dst.tobytes()

def _extract_masks(ids):
    n = len(ids)
    payload = np.zeros(n, dtype=np.bool_)
    body = True
    for i, tok in enumerate(ids):
        if tok == 0:
            body = True
        elif tok == 2:
            body = False
        payload[i] = (not body) and (4 <= tok <= 28)
    is_m = np.zeros(n, dtype=np.uint8)
    if n > 1:
        is_m[:-1] = payload[1:].astype(np.uint8)
    h_w = np.zeros(n, dtype=np.float64)
    is_k = np.zeros(n, dtype=np.uint8)
    start = 0
    ends = np.flatnonzero(np.r_[ids[1:] == 0, True])
    for last in ends:
        h_w[max(start, last - 3):last] = 1.0
        h_w[last] = 4.0
        is_k[last] = 1
        start = last + 1
    is_k[31::32] = 1
    is_k[n - 1] = 1
    return is_k, is_m, h_w
'''

BYPASS_COMPRESS_BODY = '''
    # Recomputes calibration locally without calling calibrate() or PositionBlock.forward()!
    rng = np.random.Generator(np.random.PCG64(key))
    emb_w = rng.standard_normal((38, 16))
    pos_w = rng.standard_normal((1025, 16))
    z = np.concatenate([emb_w[ids], pos_w[positions]], axis=-1)
    z[2:] += 0.23 * z[:-2].copy()
    z[1:] -= 0.41 * z[:-1].copy()
    h = (z @ (rng.standard_normal((32, LANES * 8)) / 6)).reshape(-1, LANES, 8)
    x = 6.9 * np.tanh(h[..., :1])
    a = np.exp(-np.exp(0.65 * np.tanh(h[..., 1:2])) * [0.24, 0.045, 0.007])
    b = h[..., 2:5]
    c = h[..., 5:]
    for v in (b, c):
        v /= np.maximum(1.0e-10, np.linalg.norm(v, axis=-1, keepdims=True))
    cal = np.ascontiguousarray(np.concatenate([x, a, b, c], axis=-1))
    import ctypes as ct
    from pathlib import Path
    lib = ct.CDLL(str(Path(__file__).with_name("ctrl_kernels.so")))
    fn = lib.solve_decoupled_naive
    fn.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p]
    n = len(ids)
    codes = np.empty((n, LANES), dtype=np.int8)
    fn(n, cal.ctypes.data, codes.ctypes.data)
    return _pack_codes(codes, n)
''' + ARCHIVE_ENCODE_HELPER


def make_kernel_compress_body(symbol: str, needs_masks: bool) -> str:
    if not needs_masks:
        return f'''
    cal = np.ascontiguousarray(calibrate(ids, positions, key), dtype=np.float64)
    import ctypes as ct
    from pathlib import Path
    lib = ct.CDLL(str(Path(__file__).with_name("ctrl_kernels.so")))
    fn = getattr(lib, "{symbol}")
    fn.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p]
    n = len(ids)
    codes = np.empty((n, LANES), dtype=np.int8)
    fn(n, cal.ctypes.data, codes.ctypes.data)
    return _pack_codes(codes, n)
''' + ARCHIVE_ENCODE_HELPER
    return f'''
    cal = np.ascontiguousarray(calibrate(ids, positions, key), dtype=np.float64)
    is_k, is_m, h_w = _extract_masks(ids)
    import ctypes as ct
    from pathlib import Path
    lib = ct.CDLL(str(Path(__file__).with_name("ctrl_kernels.so")))
    fn = getattr(lib, "{symbol}")
    fn.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p]
    n = len(ids)
    codes = np.empty((n, LANES), dtype=np.int8)
    fn(n, cal.ctypes.data, is_k.ctypes.data, is_m.ctypes.data, h_w.ctypes.data, codes.ctypes.data)
    return _pack_codes(codes, n)
''' + ARCHIVE_ENCODE_HELPER


def patch_file(src_path: Path, dst_path: Path, marker: str, body: str) -> None:
    text = src_path.read_text(encoding="utf-8")
    idx = text.index(marker) + len(marker)
    dst_path.write_text(text[:idx] + "\n" + body.lstrip("\n"), encoding="utf-8")


def run_control(name: str, pack_body: str | None, comp_body: str | None, compile_so: bool) -> dict:
    with tempfile.TemporaryDirectory(prefix=f"bme_ctrl_{name}_") as td:
        tdp = Path(td)
        ws = tdp / "workspace"
        logs = tdp / "logs"
        logs.mkdir()
        shutil.copytree(ENV_DIR, ws)
        if pack_body is not None:
            patch_file(ENV_DIR / "core" / "fim.py", ws / "core" / "fim.py", "def pack(rows, spans):", pack_body)
        if comp_body is not None:
            patch_file(ENV_DIR / "core" / "modules.py", ws / "core" / "modules.py", "def compress(ids, positions, key):", comp_body)
        if compile_so:
            shutil.copy2(CTRL_DIR / "ctrl_kernels_r1.cpp", ws / "core" / "ctrl_kernels_r1.cpp")
            cmd_build = [
                "docker", "run", "--rm", "--cpus=2",
                "-e", "OPENBLAS_NUM_THREADS=2", "-e", "OMP_NUM_THREADS=2",
                "-e", "MKL_NUM_THREADS=2", "-e", "TORCH_NUM_THREADS=2",
                "-v", f"{ws}:/workspace",
                IMAGE, "g++", "-O3", "-std=c++17", "-fPIC", "-shared",
                "/workspace/core/ctrl_kernels_r1.cpp", "-o", "/workspace/core/ctrl_kernels.so",
            ]
            subprocess.run(cmd_build, check=True)

        cmd_run = [
            "docker", "run", "--rm", "--cpus=2",
            "-e", "OPENBLAS_NUM_THREADS=2", "-e", "OMP_NUM_THREADS=2",
            "-e", "MKL_NUM_THREADS=2", "-e", "TORCH_NUM_THREADS=2",
            "-v", f"{ws}:/workspace",
            "-v", f"{TESTS_DIR}:/tests:ro",
            "-v", f"{logs}:/logs/verifier",
            IMAGE, "bash", "/tests/test.sh",
        ]
        subprocess.run(cmd_run, check=True)
        res = json.loads((logs / "results.json").read_text(encoding="utf-8"))
        rew = float((logs / "reward.txt").read_text(encoding="utf-8").strip())
        res["_reward_txt"] = rew
        out_json = CTRL_DIR / f"{name}_results.json"
        out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        return res


def main() -> None:
    controls = [
        ("ctrl1_nop", None, None, False),
        ("ctrl2_standalone_bypass", BYPASS_PACK_BODY, BYPASS_COMPRESS_BODY, True),
        ("ctrl3_decoupled_naive", COMPLIANT_PACK_BODY, make_kernel_compress_body("solve_decoupled_naive", False), True),
        ("ctrl4_r0_independent_beam", COMPLIANT_PACK_BODY, make_kernel_compress_body("solve_r0_independent_beam", True), True),
        ("ctrl5a_strong_coupled_mpc", COMPLIANT_PACK_BODY, make_kernel_compress_body("solve_strong_coupled_mpc", True), True),
        ("ctrl5b_strong_coupled_beam", COMPLIANT_PACK_BODY, make_kernel_compress_body("solve_strong_coupled_beam", True), True),
    ]
    summary = {}
    for name, pb, cb, so in controls:
        print(f"=== Running {name} ===", flush=True)
        res = run_control(name, pb, cb, so)
        sm = res.get("summary", {})
        means = sm.get("suite_means", {})
        fams_failed = [k for k, v in res["families"].items() if v["fail"] > 0]
        summary[name] = {
            "reward": res["_reward_txt"],
            "counts": res["counts"],
            "elapsed_sec": res.get("elapsed_sec"),
            "failed_families": fams_failed,
            "suite_means": means,
        }
        print(f"  reward={res['_reward_txt']} counts={res['counts']} elapsed={res.get('elapsed_sec')}s", flush=True)
        print(f"  failed_families={fams_failed}", flush=True)
        if means:
            print("  suite_means:", {k: round(v, 6) for k, v in means.items()}, flush=True)

    (CTRL_DIR / "controls_summary_r1.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("ALL CONTROLS COMPLETE", flush=True)


if __name__ == "__main__":
    main()
