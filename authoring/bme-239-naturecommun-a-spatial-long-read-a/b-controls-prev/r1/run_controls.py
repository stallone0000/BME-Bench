"""Run all Round-1 independent wrong controls + archived r0_winner against frozen tests/test.sh."""
import json
import os
import subprocess
import sys

TASK_DIR = "/data/shared/benchmarks/bme-bench/tasks/bme-239-naturecommun-a-spatial-long-read-a"
AUTH_DIR = "/data/shared/benchmarks/bme-bench/authoring/bme-239-naturecommun-a-spatial-long-read-a"
R1_DIR = os.path.join(AUTH_DIR, "b-controls", "r1")
RES_DIR = os.path.join(R1_DIR, "results")
IMAGE = "bmebench-b-bme-239-naturecommun-a-spatial-long-read-a:verify"

CONTROLS = [
    ("ctrl1_nop", None, None, None),
    ("ctrl2_bypass", os.path.join(R1_DIR, "ctrl2_bypass"), "/cand", "cp /cand/*.py /workspace/"),
    ("ctrl3_naive", os.path.join(R1_DIR, "ctrl3_naive"), "/cand", "cp /cand/*.py /workspace/"),
    ("ctrl4_strong", os.path.join(R1_DIR, "ctrl4_strong"), "/cand", "cp /cand/*.py /workspace/"),
    ("ctrl5_r0_winner", os.path.join(AUTH_DIR, "a-controls", "r0_winner"), "/solution", "bash /solution/solve.sh"),
]


def main():
    os.makedirs(RES_DIR, exist_ok=True)
    summary = []
    for name, cand_dir, mount_pt, prep_cmd in CONTROLS:
        out_sub = os.path.join(RES_DIR, name)
        os.makedirs(out_sub, exist_ok=True)
        cmd = [
            "docker", "run", "--rm", "--cpus=2",
            "-e", "OPENBLAS_NUM_THREADS=2",
            "-e", "OMP_NUM_THREADS=2",
            "-e", "MKL_NUM_THREADS=2",
            "-e", "TORCH_NUM_THREADS=2",
            "-v", f"{TASK_DIR}/tests:/tests:ro",
            "-v", f"{out_sub}:/logs/verifier",
        ]
        if cand_dir is not None:
            cmd.extend(["-v", f"{cand_dir}:{mount_pt}:ro"])
        inner = (f"{prep_cmd} && " if prep_cmd else "") + "/tests/test.sh"
        cmd.extend([IMAGE, "bash", "-c", inner])
        print(f"=== Running {name} ===", flush=True)
        p = subprocess.run(cmd, capture_output=True, text=True)
        print(p.stdout.strip(), flush=True)
        if p.stderr.strip():
            print("STDERR:", p.stderr.strip()[-400:], flush=True)
        res_path = os.path.join(out_sub, "results.json")
        rew_path = os.path.join(out_sub, "reward.txt")
        data = json.load(open(res_path))
        rew = float(open(rew_path).read().strip())
        sla_fails = sum(1 for c in data["cases"] if c["name"].startswith("limit_") and not c["passed"])
        struct_fails = sum(1 for c in data["cases"] if c["family"] == "structural" and not c["passed"])
        summary.append({
            "name": name,
            "reward": rew,
            "pass": data["counts"]["pass"],
            "total": data["counts"]["total"],
            "fail": data["counts"]["fail"],
            "struct_fails": struct_fails,
            "sla_fails": sla_fails,
            "runtime_sec": data.get("runtime_sec"),
            "fatal_error": data.get("fatal_error"),
            "pooled": data.get("metrics", {}).get("pooled", {}),
        })

    print("\n=== WRONG CONTROLS SUMMARY ===")
    for s in summary:
        print(f"{s['name']:18s} reward={s['reward']:.1f} pass={s['pass']:2d}/{s['total']:2d} "
              f"struct_fail={s['struct_fails']} sla_fail={s['sla_fails']:2d}/35 time={s['runtime_sec']}s "
              f"fatal={s['fatal_error']}")
        if s["pooled"]:
            p = s["pooled"]
            print(f"   pooled: spatial={p['spatial']:.4f} identity={p['identity']:.4f} "
                  f"family={p['family']:.4f} phantom={p['phantom']:.4f} lost_rep={p['lost_rep']:.4f}")
    with open(os.path.join(RES_DIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
