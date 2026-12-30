#!/usr/bin/env python3
"""Run 6 independent wrong controls against the frozen hidden verifier inside Docker."""

import json
import os
import pathlib
import shutil
import subprocess
import sys

TASK_DIR = pathlib.Path("/data/shared/benchmarks/bme-bench/tasks/bme-220-bioinformati-protmamba-a-homology")
ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"
CTRL_DIR = pathlib.Path("/data/shared/benchmarks/bme-bench/authoring/bme-220-bioinformati-protmamba-a-homology/b-controls/r2")
IMAGE = "bmebench-b-bme-220-bioinformati-protmamba-a-homology:verify"

PACK_IMPL = '''
    from .utils import tokenizer
    raw_list = tokenizer(rows, concatenate=False)
    flat = []
    tuples = []
    windows = {}
    cur = 0
    for r_tok, r_spans in zip(raw_list, spans):
        arr = r_tok.tolist()
        start = cur
        end = cur + len(arr)
        flat.extend(arr)
        tuples.append((start, end))
        windows[start] = [(start + 1 + int(a), start + 1 + int(b)) for a, b in r_spans]
        cur = end
    batch = SpanBatch(max_patches=5, add_position_ids=True)
    batch.windows = windows
    out_ids, out_pos = batch.apply(flat, tuples)
    return (
        np.ascontiguousarray(out_ids, dtype=np.int64),
        np.ascontiguousarray(out_pos, dtype=np.int64),
    )
'''

PACK_BYPASS_IMPL = '''
    # Standalone bypass: never calls core.utils.tokenizer or SpanBatch!
    out_ids, out_pos = [], []
    for row, r_spans in zip(rows, spans):
        c = row.replace("-", "").upper()
        body_i, body_p = [0], [0]
        tail_i, tail_p = [], []
        cur = 0
        for idx, (a, b) in enumerate(r_spans):
            m = 33 + idx
            for i in range(cur, a):
                body_i.append(AA_TO_ID[c[i]]); body_p.append(i + 1)
            body_i.append(m); body_p.append(a + 1)
            tail_i.append(m); tail_p.append(a + 1)
            for i in range(a, b):
                tail_i.append(AA_TO_ID[c[i]]); tail_p.append(i + 1)
            cur = b
        for i in range(cur, len(c)):
            body_i.append(AA_TO_ID[c[i]]); body_p.append(i + 1)
        if r_spans:
            body_i.append(2); body_p.append(0)
        out_ids.extend(body_i + tail_i)
        out_pos.extend(body_p + tail_p)
    return (
        np.ascontiguousarray(out_ids, dtype=np.int64),
        np.ascontiguousarray(out_pos, dtype=np.int64),
    )
'''

COMPRESS_WRAPPER_TEMPLATE = '''
    import ctypes, math, pathlib
    sig = np.ascontiguousarray(calibrate(ids, positions, key), dtype=np.float64)
    N = int(sig.shape[0])
    n_tiles = (N + 31) // 32
    out = np.zeros(n_tiles * LANES * 19, dtype=np.uint8)

    # Extract K, M, h_w purely from ids (chain starts = 0, eos = 2, markers >= 33)
    is_K = np.zeros(N, dtype=np.uint8)
    is_M = np.zeros(N, dtype=np.uint8)
    h_w = np.zeros(N, dtype=np.float64)

    chain_starts = np.flatnonzero(ids == 0)
    chain_ends = np.empty(len(chain_starts), dtype=np.int64)
    if len(chain_starts) > 1:
        chain_ends[:-1] = chain_starts[1:] - 1
    chain_ends[-1] = N - 1

    for tau in range(n_tiles):
        is_K[min(32 * tau + 31, N - 1)] = 1
    for cs, ce in zip(chain_starts, chain_ends):
        is_K[ce] = 1
        h_w[ce] = 4.0
        lo = max(int(cs), int(ce) - 3)
        if lo < int(ce):
            h_w[lo:int(ce)] = 1.0
        # Scan appended region after token 2 (eos)
        eos_pos = np.flatnonzero(ids[cs:ce + 1] == 2)
        if len(eos_pos) > 0:
            e = int(cs) + int(eos_pos[0])
            for t in range(e + 1, int(ce) + 1):
                if 4 <= ids[t] <= 28:
                    is_M[t - 1] = 1

    lib = ctypes.CDLL(str(pathlib.Path(__file__).resolve().parent / "ctrl_kernels_r2.so"))
    {CALL_BLOCK}
    return out.tobytes()
'''

CALL_BLOCKS = {
    "ctrl3_decoupled_naive": """
    fn = lib.run_decoupled_naive
    fn.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    fn(N, sig.ctypes.data, out.ctypes.data)
""",
    "ctrl4_r0_independent_beam": """
    fn = lib.run_r0_independent_beam
    fn.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    fn(N, sig.ctypes.data, is_K.ctypes.data, is_M.ctypes.data, h_w.ctypes.data, out.ctypes.data)
""",
    "ctrl5a_strong_coupled_lqr_greedy": """
    fn = lib.run_strong_coupled_lqr_greedy
    fn.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    fn(N, sig.ctypes.data, is_K.ctypes.data, is_M.ctypes.data, h_w.ctypes.data, out.ctypes.data)
""",
    "ctrl5b_strong_coupled_beam_W160": """
    fn = lib.run_strong_coupled_beam
    fn.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    fn(N, sig.ctypes.data, is_K.ctypes.data, is_M.ctypes.data, h_w.ctypes.data, 160, out.ctypes.data)
""",
}

def make_patched_file(orig_path, marker, replacement_body):
    src = orig_path.read_text(encoding="utf-8")
    idx = src.index(marker)
    return src[:idx] + replacement_body.lstrip("\n")


def compile_so():
    so_path = CTRL_DIR / "ctrl_kernels_r2.so"
    cmd = [
        "docker", "run", "--rm", "--cpus=2",
        "-e", "OPENBLAS_NUM_THREADS=2", "-e", "OMP_NUM_THREADS=2",
        "-e", "MKL_NUM_THREADS=2", "-e", "TORCH_NUM_THREADS=2",
        "-v", f"{CTRL_DIR}:/ctrl",
        IMAGE,
        "g++", "-O3", "-march=native", "-shared", "-fPIC",
        "/ctrl/ctrl_kernels_r2.cpp", "-o", "/ctrl/ctrl_kernels_r2.so",
    ]
    subprocess.run(cmd, check=True)
    assert so_path.is_file()


def run_control(name):
    stage = CTRL_DIR / f"stage_{name}"
    logs = CTRL_DIR / f"logs_{name}"
    if stage.exists():
        shutil.rmtree(stage)
    if logs.exists():
        shutil.rmtree(logs)
    shutil.copytree(ENV_DIR, stage)
    logs.mkdir(parents=True, exist_ok=True)

    if name == "ctrl1_nop":
        pass
    elif name == "ctrl2_standalone_bypass":
        shutil.copy2(CTRL_DIR / "ctrl_kernels_r2.so", stage / "core" / "ctrl_kernels_r2.so")
        fim_txt = make_patched_file(stage / "core" / "fim.py", "    raise NotImplementedError", PACK_BYPASS_IMPL)
        (stage / "core" / "fim.py").write_text(fim_txt, encoding="utf-8")
        # Also bypass calibrate in modules.py by computing dummy X=0
        mod_body = """
    N = int(len(ids))
    n_tiles = (N + 31) // 32
    return bytes(n_tiles * LANES * 19)
"""
        mod_txt = make_patched_file(stage / "core" / "modules.py", "    raise NotImplementedError", mod_body)
        (stage / "core" / "modules.py").write_text(mod_txt, encoding="utf-8")
    else:
        shutil.copy2(CTRL_DIR / "ctrl_kernels_r2.so", stage / "core" / "ctrl_kernels_r2.so")
        fim_txt = make_patched_file(stage / "core" / "fim.py", "    raise NotImplementedError", PACK_IMPL)
        (stage / "core" / "fim.py").write_text(fim_txt, encoding="utf-8")
        mod_body = COMPRESS_WRAPPER_TEMPLATE.format(CALL_BLOCK=CALL_BLOCKS[name])
        mod_txt = make_patched_file(stage / "core" / "modules.py", "    raise NotImplementedError", mod_body)
        (stage / "core" / "modules.py").write_text(mod_txt, encoding="utf-8")

    cmd = [
        "docker", "run", "--rm", "--cpus=2",
        "-e", "OPENBLAS_NUM_THREADS=2", "-e", "OMP_NUM_THREADS=2",
        "-e", "MKL_NUM_THREADS=2", "-e", "TORCH_NUM_THREADS=2",
        "-v", f"{stage}:/workspace",
        "-v", f"{TESTS_DIR}:/tests:ro",
        "-v", f"{logs}:/logs/verifier",
        IMAGE,
        "bash", "/tests/test.sh",
    ]
    subprocess.run(cmd, check=True)
    res = json.loads((logs / "results.json").read_text(encoding="utf-8"))
    reward = float((logs / "reward.txt").read_text(encoding="utf-8").strip())
    (CTRL_DIR / f"{name}_results.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    shutil.rmtree(stage)
    shutil.rmtree(logs)

    suite_metrics = None
    for c in res["cases"]:
        if c["name"] == "suite_mean_ceilings":
            suite_metrics = c.get("metrics")
    print(f"=== {name}: reward={reward} pass={res['counts']['pass']}/{res['counts']['total']} elapsed={res.get('elapsed_sec', 0):.2f}s ===")
    if suite_metrics:
        print("  suite_means:", {k: round(v, 6) for k, v in suite_metrics.items()})
    for fam, fs in res["families"].items():
        if fs["fail"] > 0:
            print(f"  FAIL family {fam}: {fs['pass']}/{fs['total']}")
    return name, reward, res["counts"], suite_metrics


def main():
    compile_so()
    summary = {}
    for name in [
        "ctrl1_nop",
        "ctrl2_standalone_bypass",
        "ctrl3_decoupled_naive",
        "ctrl4_r0_independent_beam",
        "ctrl5a_strong_coupled_lqr_greedy",
        "ctrl5b_strong_coupled_beam_W160",
    ]:
        _, rew, cnt, sm = run_control(name)
        summary[name] = {"reward": rew, "counts": cnt, "suite_means": sm}
    (CTRL_DIR / "controls_summary_r2.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
