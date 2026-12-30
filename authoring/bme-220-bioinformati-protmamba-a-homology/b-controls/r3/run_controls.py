#!/usr/bin/env python3
"""Run independent Role B wrong controls inside isolated Docker containers."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path("/data/shared/benchmarks/bme-bench")
TASK_DIR = ROOT / "tasks/bme-220-bioinformati-protmamba-a-homology"
AUTH_DIR = ROOT / "authoring/bme-220-bioinformati-protmamba-a-homology"
CTRL_DIR = AUTH_DIR / "b-controls/r3"
IMAGE = "bmebench-b-bme-220-bioinformati-protmamba-a-homology:verify"

PACK_IMPL = '''
    from .utils import tokenizer
    toks = tokenizer(rows, concatenate=False)
    flat = []
    tuples = []
    windows = {}
    cur = 0
    for r_tok, r_spans in zip(toks, spans):
        seq = r_tok.tolist()
        start = cur
        end = cur + len(seq)
        flat.extend(seq)
        tuples.append((start, end))
        windows[start] = [(start + 1 + int(a), start + 1 + int(b)) for a, b in r_spans]
        cur = end
    batch = SpanBatch(max_patches=5, add_position_ids=True)
    batch.windows = windows
    out_ids, out_pos = batch.apply(flat, tuples)
    return np.ascontiguousarray(out_ids, dtype=np.int64), np.ascontiguousarray(out_pos, dtype=np.int64)
'''

BYPASS_PACK_IMPL = '''
    aa = {c: 4 + i for i, c in enumerate("LAGVSERTIDPKQNFYMHWCXBUZO")}
    out_ids, out_pos = [], []
    for row, r_spans in zip(rows, spans):
        cl = row.replace("-", "").upper()
        body_i, body_p = [0], [0]
        app_i, app_p = [], []
        cur = 0
        for idx, (a, b) in enumerate(r_spans):
            m = 33 + idx
            for i in range(cur, a):
                body_i.append(aa[cl[i]]); body_p.append(i + 1)
            body_i.append(m); body_p.append(a + 1)
            app_i.append(m); app_p.append(a + 1)
            for i in range(a, b):
                app_i.append(aa[cl[i]]); app_p.append(i + 1)
            cur = b
        for i in range(cur, len(cl)):
            body_i.append(aa[cl[i]]); body_p.append(i + 1)
        if r_spans:
            body_i.append(2); body_p.append(0)
        out_ids.extend(body_i + app_i)
        out_pos.extend(body_p + app_p)
    return np.ascontiguousarray(out_ids, dtype=np.int64), np.ascontiguousarray(out_pos, dtype=np.int64)
'''

DECOUPLED_COMPRESS_IMPL = '''
    sig = np.ascontiguousarray(calibrate(ids, positions, key), dtype=np.float64)
    N = int(sig.shape[0])
    n_tiles = (N + 31) // 32
    out = bytearray(n_tiles * LANES * 19)
    X = sig[:, :, 0]
    for tile in range(n_tiles):
        base = tile * 32
        live = min(32, N - base)
        for l in range(LANES):
            rec_off = (tile * LANES + l) * 19
            # Pick up to 4 samples closest to half-integers for refinement
            cands = []
            for s in range(live):
                x = float(X[base + s, l])
                fx = float(np.floor(x))
                if x != fx:
                    cands.append((abs((x - fx) - 0.5), s))
            cands.sort()
            ref_pos = sorted(s for _, s in cands[:4])
            ref_set = set(ref_pos)
            for s in range(live):
                x = float(X[base + s, l])
                fx = int(np.floor(x))
                if x == float(fx):
                    nib = fx
                elif s in ref_set:
                    nib = fx
                else:
                    nib = fx if (x - fx) < 0.5 else fx + 1
                u4 = nib & 0x0F
                if (s & 1) == 0:
                    out[rec_off + (s >> 1)] |= u4
                else:
                    out[rec_off + (s >> 1)] |= (u4 << 4)
            word = len(ref_pos)
            for j, pos in enumerate(ref_pos):
                word |= (pos << (3 + 5 * j))
            out[rec_off + 16] = word & 0xFF
            out[rec_off + 17] = (word >> 8) & 0xFF
            out[rec_off + 18] = (word >> 16) & 0xFF
    return bytes(out)
'''

STRONG_MITM_COMPRESS_IMPL = '''
    import ctypes, pathlib
    sig = np.ascontiguousarray(calibrate(ids, positions, key), dtype=np.float64)
    N = int(sig.shape[0])
    n_tiles = (N + 31) // 32
    out = np.zeros(n_tiles * LANES * 19, dtype=np.uint8)
    is_K = np.zeros(N, dtype=np.uint8)
    is_M = np.zeros(N, dtype=np.uint8)
    h_w = np.zeros(N, dtype=np.float64)
    cs_arr = np.flatnonzero(ids == 0)
    ce_arr = np.empty(len(cs_arr), dtype=np.int64)
    if len(cs_arr) > 1:
        ce_arr[:-1] = cs_arr[1:] - 1
    ce_arr[-1] = N - 1
    for tau in range(n_tiles):
        is_K[min(32 * tau + 31, N - 1)] = 1
    for cs, ce in zip(cs_arr, ce_arr):
        is_K[ce] = 1
        h_w[ce] = 4.0
        lo = max(int(cs), int(ce) - 3)
        if lo < int(ce):
            h_w[lo:int(ce)] = 1.0
        eos_pos = np.flatnonzero(ids[cs:ce + 1] == 2)
        if len(eos_pos) > 0:
            e = int(cs) + int(eos_pos[0])
            for t in range(e + 1, int(ce) + 1):
                if 4 <= ids[t] <= 28:
                    is_M[t - 1] = 1
    lib = ctypes.CDLL(str(pathlib.Path(__file__).resolve().parent / "ctrl_strong_mitm.so"))
    fn = lib.solve_strong_pair_beam_mitm
    fn.argtypes = [
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_void_p,
    ]
    fn.restype = None
    fn(N, sig.ctypes.data, is_K.ctypes.data, is_M.ctypes.data, h_w.ctypes.data,
       256, 20, 45.0, 1.4, 2.2, 1.1, 0.08, 1e14, out.ctypes.data)
    return out.tobytes()
'''


def patch_workspace(ws: Path, fim_body: str | None, mod_body: str | None):
    if fim_body is not None:
        fim_p = ws / "core/fim.py"
        txt = fim_p.read_text()
        marker = "def pack(rows, spans):"
        prefix = txt[: txt.index(marker) + len(marker)]
        fim_p.write_text(prefix + "\n" + fim_body.lstrip("\n"))
    if mod_body is not None:
        mod_p = ws / "core/modules.py"
        txt = mod_p.read_text()
        marker = "def compress(ids, positions, key):"
        prefix = txt[: txt.index(marker) + len(marker)]
        mod_p.write_text(prefix + "\n" + mod_body.lstrip("\n"))


def run_control(name: str, setup_fn):
    print(f"\n=== Running control: {name} ===", flush=True)
    with tempfile.TemporaryDirectory(prefix=f"bctrl-{name}-") as td:
        tdp = Path(td)
        ws = tdp / "workspace"
        logs = tdp / "logs"
        logs.mkdir()
        shutil.copytree(TASK_DIR / "environment", ws)
        build_cmd = setup_fn(ws)

        cmd_inner = (build_cmd + " && " if build_cmd else "") + "/tests/test.sh"
        proc = subprocess.run(
            [
                "docker", "run", "--rm", "--cpus=2", "--memory=4g",
                "-e", "OPENBLAS_NUM_THREADS=2",
                "-e", "OMP_NUM_THREADS=2",
                "-e", "MKL_NUM_THREADS=2",
                "-e", "TORCH_NUM_THREADS=2",
                "-v", f"{ws}:/workspace",
                "-v", f"{TASK_DIR / 'tests'}:/tests:ro",
                "-v", f"{logs}:/logs/verifier",
                IMAGE,
                "bash", "-lc", cmd_inner,
            ],
            capture_output=True,
            text=True,
            timeout=620,
        )
        res_file = logs / "results.json"
        rew_file = logs / "reward.txt"
        reward = float(rew_file.read_text().strip()) if rew_file.exists() else -1.0
        results = json.loads(res_file.read_text()) if res_file.exists() else {}
        (CTRL_DIR / f"{name}_results.json").write_text(json.dumps(results, indent=2) + "\n")
        counts = results.get("counts", {})
        print(f"Control {name}: reward={reward} counts={counts}", flush=True)
        for c in results.get("cases", []):
            if c["family"] == "suite_aggregates_and_resources":
                print(f"  {c['id']}: {'PASS' if c['passed'] else 'FAIL'} | {c['detail']}", flush=True)
        return {"name": name, "reward": reward, "counts": counts, "families": results.get("families", {})}


def main():
    CTRL_DIR.mkdir(parents=True, exist_ok=True)
    summary = []

    # 1. nop
    summary.append(run_control("ctrl1_nop", lambda ws: ""))

    # 2. standalone_bypass
    def setup_bypass(ws):
        patch_workspace(ws, BYPASS_PACK_IMPL, DECOUPLED_COMPRESS_IMPL.replace(
            "calibrate(ids, positions, key)",
            "np.zeros((len(ids), LANES, 10), dtype=np.float64)",
        ))
        return ""
    summary.append(run_control("ctrl2_standalone_bypass", setup_bypass))

    # 3. decoupled_static
    def setup_decoupled(ws):
        patch_workspace(ws, PACK_IMPL, DECOUPLED_COMPRESS_IMPL)
        return ""
    summary.append(run_control("ctrl3_decoupled_static", setup_decoupled))

    # 4. Archived Round-2 winning strategy (ctrl6e alternating pair beam)
    def setup_r2_winner(ws):
        shutil.copy(AUTH_DIR / "a-controls/ctrl6e/kernel.cpp", ws / "core/r2_kernel.cpp")
        shutil.copy(AUTH_DIR / "a-controls/ctrl6e/solve.sh", ws / "r2_solve.sh")
        return "sed -i 's|/solution/kernel.cpp|/workspace/core/r2_kernel.cpp|g' /workspace/r2_solve.sh && bash /workspace/r2_solve.sh"
    summary.append(run_control("ctrl4_r2_winner_alt_beam", setup_r2_winner))

    # 5. Round-3 adversarial strong competent baseline: 8-token per-pair beam + 3+3 MITM join
    def setup_strong_mitm(ws):
        shutil.copy(CTRL_DIR / "ctrl_strong_mitm.cpp", ws / "core/ctrl_strong_mitm.cpp")
        patch_workspace(ws, PACK_IMPL, STRONG_MITM_COMPRESS_IMPL)
        return "g++ -O3 -std=c++17 -shared -fPIC /workspace/core/ctrl_strong_mitm.cpp -o /workspace/core/ctrl_strong_mitm.so"
    summary.append(run_control("ctrl5_strong_pair_beam_mitm", setup_strong_mitm))

    (CTRL_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== SUMMARY ===")
    for s in summary:
        print(s)


if __name__ == "__main__":
    main()
