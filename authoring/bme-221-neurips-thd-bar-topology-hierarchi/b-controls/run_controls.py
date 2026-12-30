"""Run Role B's frozen tests/test.sh against Independent ExactBayes Reference + 6 Wrong Controls.

Each control is injected cleanly into a temporary copy of /workspace inside the container
(never modifying tasks/.../environment/) and evaluated via /tests/test.sh.
"""
import json
import os
import subprocess
import tempfile
import shutil

TASK_DIR = "/data/shared/benchmarks/bme-bench/tasks/bme-221-neurips-thd-bar-topology-hierarchi"
CONTROLS_DIR = "/data/shared/benchmarks/bme-bench/authoring/bme-221-neurips-thd-bar-topology-hierarchi/b-controls"
IMAGE = "bmebench-b-bme-221-neurips-thd-bar-topology-hierarchi:verify"

BASE_QUANT = open(os.path.join(TASK_DIR, "environment/model/norm_ms_quantizer.py"), "r").read()
MARKER = "    # Editable streaming encoder\n"
PREFIX = BASE_QUANT[: BASE_QUANT.index(MARKER) + len(MARKER)]


def make_wrapper(solver_class_name):
    return (
        PREFIX
        + f"""    def forward(self, frame):
        if not hasattr(self, "_impl"):
            import sys
            if "/controls" not in sys.path:
                sys.path.insert(0, "/controls")
            from solvers import {solver_class_name}
            self._impl = {solver_class_name}()
        return self._impl.forward(frame)
"""
    )


STANDALONE_BYPASS_CODE = (
    PREFIX
    + """    def forward(self, frame):
        import numpy as np
        # Compilable standalone bypass: ignores hierarchical tree, pickup switching, and dynamics
        book = np.asarray(frame["book"], dtype=np.float64)
        kernels = np.asarray(frame["kernels"], dtype=np.float64)
        P = np.full((142, 5), 0.2, dtype=np.float64)
        D = self.decode(P[None, ...], book, kernels)[0]
        A = np.empty((90, 3), dtype=np.float64)
        for b in range(3):
            A[:, b] = np.hypot(D[:, 2 * b], D[:, 2 * b + 1])
        return P, A
"""
)


def run_control(name, quantizer_code):
    tmp_dir = tempfile.mkdtemp(prefix=f"bctrl_{name}_")
    try:
        ws = os.path.join(tmp_dir, "workspace")
        logs = os.path.join(tmp_dir, "logs")
        os.makedirs(logs, exist_ok=True)
        shutil.copytree(os.path.join(TASK_DIR, "environment"), ws)
        if quantizer_code is not None:
            with open(os.path.join(ws, "model/norm_ms_quantizer.py"), "w") as f:
                f.write(quantizer_code)

        cmd = [
            "docker", "run", "--rm", "--cpus=2",
            "-e", "OPENBLAS_NUM_THREADS=2",
            "-e", "OMP_NUM_THREADS=2",
            "-e", "MKL_NUM_THREADS=2",
            "-e", "TORCH_NUM_THREADS=2",
            "-v", f"{ws}:/workspace",
            "-v", f"{TASK_DIR}/tests:/tests:ro",
            "-v", f"{CONTROLS_DIR}:/controls:ro",
            "-v", f"{logs}:/logs",
            IMAGE,
            "bash", "/tests/test.sh",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
        reward_path = os.path.join(logs, "verifier/reward.txt")
        results_path = os.path.join(logs, "verifier/results.json")
        reward = float(open(reward_path).read().strip()) if os.path.isfile(reward_path) else -1.0
        res = json.load(open(results_path)) if os.path.isfile(results_path) else {}
        return {
            "name": name,
            "rc": proc.returncode,
            "reward": reward,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
            "results": res,
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main():
    controls = [
        ("independent_exact_bayes", make_wrapper("ExactBayesSolver")),
        ("ctrl1_nop", None),
        ("ctrl2_standalone_bypass", STANDALONE_BYPASS_CODE),
        ("ctrl3_decoupled_myopic_spatial", make_wrapper("MyopicExactSpatialSolver")),
        ("ctrl4_decoupled_no_pickup", make_wrapper("NoPickupCouplingSolver")),
        ("ctrl5_strong_competent_fact_mapu", make_wrapper("FactorizedTemporalMapPickupSolver")),
        ("ctrl6_strong_competent_meanfield", make_wrapper("CoordinateMeanFieldSolver")),
    ]
    summary = []
    for name, code in controls:
        print(f"\n>>> Running {name} ...")
        out = run_control(name, code)
        c = out["results"].get("counts", {})
        el = out["results"].get("elapsed_sec", -1)
        print(f"    reward={out['reward']} counts={c} elapsed={el}s")
        if out["stdout"]:
            for line in out["stdout"].splitlines()[:12]:
                print("    |", line)
        summary.append(out)

    out_path = os.path.join(CONTROLS_DIR, "control_matrix_results.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved full control matrix to {out_path}")


if __name__ == "__main__":
    main()
