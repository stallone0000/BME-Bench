#!/usr/bin/env python3
"""Test strong tuned per-lane and alternating-pair beam controls against frozen hidden verifier."""

import json
import pathlib
import shutil
import subprocess

TASK_DIR = pathlib.Path("/data/shared/benchmarks/bme-bench/tasks/bme-220-bioinformati-protmamba-a-homology")
ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"
CTRL_DIR = pathlib.Path("/data/shared/benchmarks/bme-bench/authoring/bme-220-bioinformati-protmamba-a-homology/b-controls/r2")
IMAGE = "bmebench-b-bme-220-bioinformati-protmamba-a-homology:verify"

PACK_IMPL = '''
    from .utils import tokenizer
    raw_list = tokenizer(rows, concatenate=False)
    flat, tuples, windows, cur = [], [], {}, 0
    for r_tok, r_spans in zip(raw_list, spans):
        arr = r_tok.tolist()
        start, end = cur, cur + len(arr)
        flat.extend(arr)
        tuples.append((start, end))
        windows[start] = [(start + 1 + int(a), start + 1 + int(b)) for a, b in r_spans]
        cur = end
    batch = SpanBatch(max_patches=5, add_position_ids=True)
    batch.windows = windows
    out_ids, out_pos = batch.apply(flat, tuples)
    return np.ascontiguousarray(out_ids, dtype=np.int64), np.ascontiguousarray(out_pos, dtype=np.int64)
'''

COMPRESS_TPL = '''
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
    if len(cs_arr) > 1: ce_arr[:-1] = cs_arr[1:] - 1
    ce_arr[-1] = N - 1
    for tau in range(n_tiles): is_K[min(32 * tau + 31, N - 1)] = 1
    for cs, ce in zip(cs_arr, ce_arr):
        is_K[ce] = 1
        h_w[ce] = 4.0
        lo = max(int(cs), int(ce) - 3)
        if lo < int(ce): h_w[lo:int(ce)] = 1.0
        eos_pos = np.flatnonzero(ids[cs:ce + 1] == 2)
        if len(eos_pos) > 0:
            e = int(cs) + int(eos_pos[0])
            for t in range(e + 1, int(ce) + 1):
                if 4 <= ids[t] <= 28: is_M[t - 1] = 1
    lib = ctypes.CDLL(str(pathlib.Path(__file__).resolve().parent / "tuned_controls_r2.so"))
    {CALL}
    return out.tobytes()
'''

CONFIGS = [
    (
        "ctrl6a_r0_tuned_per_lane_W384",
        """
    fn = lib.run_tuned_per_lane_beam
    fn.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                   ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_void_p]
    fn(N, sig.ctypes.data, is_K.ctypes.data, is_M.ctypes.data, h_w.ctypes.data,
       384, 65.0, 5000.0, 6000.0, 0.8, 12.0, 3.0, out.ctypes.data)
""",
    ),
    (
        "ctrl6b_alternating_pair_beam_W256_p2",
        """
    fn = lib.run_alternating_pair_beam
    fn.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                   ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_void_p]
    fn(N, sig.ctypes.data, is_K.ctypes.data, is_M.ctypes.data, h_w.ctypes.data,
       256, 2, 65.0, 5000.0, 6000.0, 0.8, 10.0, 3.0, out.ctypes.data)
""",
    ),
]

def main():
    subprocess.run([
        "docker", "run", "--rm", "--cpus=2",
        "-e", "OPENBLAS_NUM_THREADS=2", "-e", "OMP_NUM_THREADS=2",
        "-e", "MKL_NUM_THREADS=2", "-e", "TORCH_NUM_THREADS=2",
        "-v", f"{CTRL_DIR}:/ctrl", IMAGE,
        "g++", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC",
        "/ctrl/tuned_controls_r2.cpp", "-o", "/ctrl/tuned_controls_r2.so",
    ], check=True)

    for name, call_code in CONFIGS:
        stage = CTRL_DIR / f"stage_{name}"
        logs = CTRL_DIR / f"logs_{name}"
        if stage.exists(): shutil.rmtree(stage)
        if logs.exists(): shutil.rmtree(logs)
        shutil.copytree(ENV_DIR, stage)
        logs.mkdir(parents=True, exist_ok=True)
        shutil.copy2(CTRL_DIR / "tuned_controls_r2.so", stage / "core" / "tuned_controls_r2.so")

        fim_src = (stage / "core" / "fim.py").read_text()
        (stage / "core" / "fim.py").write_text(fim_src[:fim_src.index("    raise NotImplementedError")] + PACK_IMPL.lstrip("\n"))
        mod_src = (stage / "core" / "modules.py").read_text()
        (stage / "core" / "modules.py").write_text(mod_src[:mod_src.index("    raise NotImplementedError")] + COMPRESS_TPL.format(CALL=call_code).lstrip("\n"))

        subprocess.run([
            "docker", "run", "--rm", "--cpus=2",
            "-e", "OPENBLAS_NUM_THREADS=2", "-e", "OMP_NUM_THREADS=2",
            "-e", "MKL_NUM_THREADS=2", "-e", "TORCH_NUM_THREADS=2",
            "-v", f"{stage}:/workspace",
            "-v", f"{TESTS_DIR}:/tests:ro",
            "-v", f"{logs}:/logs/verifier",
            IMAGE, "bash", "/tests/test.sh",
        ], check=True)
        res = json.loads((logs / "results.json").read_text())
        reward = float((logs / "reward.txt").read_text().strip())
        (CTRL_DIR / f"{name}_results.json").write_text(json.dumps(res, indent=2) + "\n")
        shutil.rmtree(stage)
        shutil.rmtree(logs)

        sm = next((c.get("metrics") for c in res["cases"] if c["name"] == "suite_mean_ceilings"), None)
        print(f"=== {name}: reward={reward} pass={res['counts']['pass']}/{res['counts']['total']} elapsed={res.get('elapsed_sec', 0):.2f}s ===")
        if sm:
            print("  suite_means:", {k: round(v, 6) for k, v in sm.items()})
        for fam, fs in res["families"].items():
            if fs["fail"] > 0:
                print(f"  FAIL {fam}: {fs['pass']}/{fs['total']}")

if __name__ == "__main__":
    main()
