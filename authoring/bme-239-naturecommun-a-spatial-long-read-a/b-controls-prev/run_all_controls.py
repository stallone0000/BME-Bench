"""Run all 5 wrong controls + independent blind_ref through the frozen /tests/test.sh inside Docker."""
import json
import os
import shutil
import subprocess
import sys

TASK_DIR = "/data/shared/benchmarks/bme-bench/tasks/bme-239-naturecommun-a-spatial-long-read-a"
BCTRL_DIR = "/data/shared/benchmarks/bme-bench/authoring/bme-239-naturecommun-a-spatial-long-read-a/b-controls"
WS_ROOT = os.path.join(BCTRL_DIR, "workspaces")
OUT_ROOT = os.path.join(BCTRL_DIR, "results")
IMAGE = "bmebench-b-bme-239-naturecommun-a-spatial-long-read-a:verify"


def stage_control(name: str, mod_file: str | None, extra_files: list[str] = ()):
    ws = os.path.join(WS_ROOT, name)
    out = os.path.join(OUT_ROOT, name)
    if os.path.exists(ws):
        shutil.rmtree(ws)
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(ws)
    os.makedirs(out)

    # Copy base environment files
    env_dir = os.path.join(TASK_DIR, "environment")
    for fn in os.listdir(env_dir):
        if fn == "Dockerfile":
            continue
        shutil.copy2(os.path.join(env_dir, fn), os.path.join(ws, fn))

    if mod_file is not None:
        base_mod = os.path.splitext(os.path.basename(mod_file))[0]
        shutil.copy2(os.path.join(BCTRL_DIR, mod_file), os.path.join(ws, mod_file))
        with open(os.path.join(ws, "caller.py"), "w") as f:
            f.write(f"from {base_mod} import Caller\n")
        with open(os.path.join(ws, "umi_filtering.py"), "w") as f:
            f.write(f"from {base_mod} import Filter\n")

    for ef in extra_files:
        shutil.copy2(os.path.join(BCTRL_DIR, ef), os.path.join(ws, ef))

    return ws, out


def run_one(name: str, ws: str, out: str):
    cmd = [
        "docker", "run", "--rm", "--cpus=2",
        "-e", "OPENBLAS_NUM_THREADS=2",
        "-e", "OMP_NUM_THREADS=2",
        "-e", "MKL_NUM_THREADS=2",
        "-e", "TORCH_NUM_THREADS=2",
        "-v", f"{ws}:/workspace:ro",
        "-v", f"{TASK_DIR}/tests:/tests:ro",
        "-v", f"{out}:/logs/verifier",
        IMAGE,
        "/tests/test.sh",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    rew = open(os.path.join(out, "reward.txt")).read().strip()
    data = json.load(open(os.path.join(out, "results.json")))
    c = data["counts"]
    agg = data.get("aggregates", {})
    print(f"[{name:24s}] reward={rew} | pass={c['pass']:2d}/{c['total']:2d} | time={data.get('runtime_sec', 0):.2f}s | rc={res.returncode}")
    if agg:
        print(f"    AGG: sp={agg['spatial']:.5f} id={agg['identity']:.5f} fam={agg['family']:.5f} ph={agg['phantom']:.5f} lr={agg['lost_rep']:.5f}")
    else:
        fails = [x for x in data.get("cases", []) if not x["passed"]]
        for fl in fails[:3]:
            print(f"    FAIL {fl['id']}: {fl['detail']}")
    return float(rew), data


def main():
    specs = [
        ("ctrl1_nop", None, []),
        ("ctrl2_bypass", "ctrl2_bypass.py", []),
        ("ctrl3_naive", "ctrl3_naive.py", []),
        ("ctrl4_strong_classical", "ctrl4_strong_classical.py", []),
        ("ctrl4b_strong_plus", "ctrl4b_strong_plus.py", []),
        ("blind_ref", "blind_ref.py", ["libblind_dp.so"]),
    ]
    summary = {}
    for name, mf, extras in specs:
        ws, out = stage_control(name, mf, extras)
        rew, data = run_one(name, ws, out)
        summary[name] = {
            "reward": rew,
            "counts": data["counts"],
            "runtime_sec": data.get("runtime_sec"),
            "aggregates": data.get("aggregates"),
        }
    with open(os.path.join(OUT_ROOT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\nAll controls finished cleanly.")


if __name__ == "__main__":
    main()
