#!/usr/bin/env python3
"""Test extra strong-competent baselines (FPS+LBFGS and Mean+Contact-only FW+LBFGS) against frozen /tests/test.sh."""

import json
import pathlib
import shutil
import subprocess
import tempfile

TASK_DIR = pathlib.Path("/data/shared/benchmarks/bme-bench/tasks/bme-214-bioinformati-cabs-flex-standalone")
ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"
OUT_DIR = pathlib.Path("/data/shared/benchmarks/bme-bench/authoring/bme-214-bioinformati-cabs-flex-standalone/b-controls/results")
IMAGE = "bmebench-b-bme-214-bioinformati-cabs-flex-standalone:verify"

PROFILES_IMPL = '''    def profiles(self, probabilities):
        """Return state means, mean excursions and displacement correlations."""
        w = np.asarray(probabilities, dtype=np.float64)
        n = len(self.template)
        frames = np.asarray(self.coordinates, dtype=np.float64).reshape(-1, n, 3)
        M = np.einsum("sk,knc->snc", w, frames)
        diff = frames[None, :, :, :] - M[:, None, :, :]
        norms = np.linalg.norm(diff, axis=-1)
        A = np.einsum("sk,skn->sn", w, norms)
        D = np.einsum("sk,skic,skjc->sij", w, diff, diff)
        return M, A, D
'''

LBFGS_TAIL = '''
        Mf = np.einsum("sf,fnc->snc", p, X)
        df = X[None, :, :, :] - Mf[:, None, :, :]
        Af = np.einsum("sf,sfn->sn", p, np.linalg.norm(df, axis=-1))
        Df = np.einsum("sf,sfic,sfjc->sij", p, df, df)
        Hf = p @ C
        V = np.trace(Df, axis1=1, axis2=2)
        J = np.sum(Hf * (1.0 - Hf), axis=1)

        Xs, Cs, bs = X[selected], C[selected], bias[:, selected]
        u0 = np.full(k, 1.0 / k, dtype=np.float64)
        th0 = np.log(u0)
        wM, wA, wD, wH = 1.0 / 0.0216**2, 1.0 / 0.0219**2, 1.0 / 0.0364**2, 1.0 / 0.0908**2
        invS = 1.0 / S

        def loss_and_grad(theta):
            th = theta - np.max(theta)
            u = np.exp(th)
            u /= u.sum()
            ub = bs * u[None, :]
            q = ub / ub.sum(axis=1, keepdims=True)
            Ma = np.einsum("sk,knc->snc", q, Xs)
            diff = Xs[None, :, :, :] - Ma[:, None, :, :]
            norms = np.linalg.norm(diff, axis=-1)
            Aa = np.einsum("sk,skn->sn", q, norms)
            Da = np.einsum("sk,skic,skjc->sij", q, diff, diff)
            Ha = q @ Cs
            dM, dA, dD, dH = Ma - Mf, Aa - Af, Da - Df, Ha - Hf
            loss = float(
                wM * np.mean(np.sum(dM * dM, axis=(1, 2)) / V)
                + wA * np.mean(np.sum(dA * dA, axis=1) / V)
                + wD * np.mean(np.sum(dD * dD, axis=(1, 2)) / (V * V))
                + wH * np.mean(np.sum(dH * dH, axis=1) / J)
            )
            unit = diff / np.maximum(norms, 1e-12)[:, :, :, None]
            gA = (2.0 * wA * invS / V)[:, None] * dA
            gM = (2.0 * wM * invS / V)[:, None, None] * dM - np.einsum("sn,sk,sknc->snc", gA, q, unit)
            gD = (2.0 * wD * invS / (V * V))[:, None, None] * dD
            gH = (2.0 * wH * invS / J)[:, None] * dH
            gq = (
                np.einsum("snc,knc->sk", gM, Xs)
                + np.einsum("sn,skn->sk", gA, norms)
                + np.sum(diff * np.einsum("sij,skjc->skic", gD, diff), axis=(2, 3))
                + (gH @ Cs.T)
            )
            g_theta = np.sum(q * (gq - np.sum(q * gq, axis=1, keepdims=True)), axis=0)
            return loss, g_theta

        res = minimize(loss_and_grad, th0, jac=True, method="L-BFGS-B", options={"maxiter": 80, "ftol": 1e-12})
        th = res.x - np.max(res.x)
        u = np.exp(th)
        u = np.maximum(u, 1e-12)
        u /= u.sum()
        return selected, u
'''

CTRL4C_FPS_IMPL = '''    def reduce(self, k, base, bias):
        """Control 4c: Farthest-point sampling (MaxMin diversity) + analytic-gradient L-BFGS reweighting."""
        from scipy.optimize import minimize
        k = int(k)
        n = len(self.trajectory.template)
        X = np.asarray(self.trajectory.coordinates, dtype=np.float64).reshape(-1, n, 3)
        C = np.asarray(self.selection, dtype=np.float64)
        base = np.asarray(base, dtype=np.float64)
        bias = np.asarray(bias, dtype=np.float64)
        F = X.shape[0]
        S = bias.shape[0]
        p = bias * base[None, :]
        p /= p.sum(axis=1, keepdims=True)
        p_bar = p.mean(axis=0)

        flat_x = X.reshape(F, -1)
        xc = flat_x - flat_x.mean(axis=0)
        flat_x = xc / (np.sqrt(np.mean(np.sum(xc * xc, axis=1))) + 1e-8)
        cc = C - C.mean(axis=0)
        flat_c = cc / (np.sqrt(np.mean(np.sum(cc * cc, axis=1))) + 1e-8)
        feat = np.hstack([flat_x, 0.5 * flat_c])
        sq = np.sum(feat * feat, axis=1)
        D2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (feat @ feat.T), 0.0)

        sel = [int(np.argmin(D2 @ p_bar))]
        min_d = D2[sel[0]].copy()
        while len(sel) < k:
            min_d[sel] = -1.0
            sel.append(int(np.argmax(min_d)))
            min_d = np.minimum(min_d, D2[sel[-1]])
        selected = np.array(sel, dtype=np.int64)
''' + LBFGS_TAIL


def make_edited(src_path, impl):
    raw = src_path.read_text(encoding="utf-8")
    marker = "    # EDIT BELOW\n"
    idx = raw.index(marker) + len(marker)
    return raw[:idx] + impl


def main():
    for name, impl in [("ctrl4c_strong_fps_reweight", CTRL4C_FPS_IMPL)]:
        with tempfile.TemporaryDirectory(prefix=f"ctrl_{name}_") as tmp:
            ws = pathlib.Path(tmp) / "workspace"
            logs = pathlib.Path(tmp) / "logs"
            logs.mkdir()
            shutil.copytree(ENV_DIR, ws)
            (ws / "trajectory.py").write_text(make_edited(ENV_DIR / "trajectory.py", PROFILES_IMPL))
            (ws / "cluster.py").write_text(make_edited(ENV_DIR / "cluster.py", impl))
            cmd = [
                "docker", "run", "--rm", "--cpus=2",
                "-e", "OPENBLAS_NUM_THREADS=1",
                "-e", "OMP_NUM_THREADS=1",
                "-e", "MKL_NUM_THREADS=1",
                "-e", "TORCH_NUM_THREADS=1",
                "-v", f"{ws}:/workspace",
                "-v", f"{TESTS_DIR}:/tests:ro",
                "-v", f"{logs}:/logs/verifier",
                IMAGE,
                "bash", "/tests/test.sh",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            rew = (logs / "reward.txt").read_text().strip()
            res = json.loads((logs / "results.json").read_text())
            shutil.copy2(logs / "results.json", OUT_DIR / f"{name}_results.json")
            print(f"=== {name} | reward={rew} ===")
            print(proc.stdout.strip())
            failed_fams = {k: v for k, v in res.get("families", {}).items() if v.get("fail", 0) > 0}
            print("failed_families:", failed_fams)


if __name__ == "__main__":
    main()
