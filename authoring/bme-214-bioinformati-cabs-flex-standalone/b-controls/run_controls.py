#!/usr/bin/env python3
"""Run 5 independent wrong controls + independent Role-B prototype against frozen /tests/test.sh."""

import json
import os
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

CTRL3_CLUSTER_IMPL = '''    def reduce(self, k, base, bias):
        """Control 3: Decoupled classical RMSD k-medoids with base cluster weights."""
        k = int(k)
        n = len(self.trajectory.template)
        X = np.asarray(self.trajectory.coordinates, dtype=np.float64).reshape(-1, n, 3)
        F = X.shape[0]
        base = np.asarray(base, dtype=np.float64)
        flat = X.reshape(F, -1)
        sq = np.sum(flat * flat, axis=1)
        D2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (flat @ flat.T), 0.0)
        medoids = [int(np.argmin(D2 @ base))]
        min_d = D2[medoids[0]].copy()
        while len(medoids) < k:
            cand = int(np.argmax(min_d * base))
            if cand in medoids:
                cand = next(i for i in range(F) if i not in medoids)
            medoids.append(cand)
            min_d = np.minimum(min_d, D2[cand])
        medoids = np.array(medoids, dtype=np.int64)
        for _ in range(10):
            assign = np.argmin(D2[medoids], axis=0)
            changed = False
            for ci in range(k):
                members = np.where(assign == ci)[0]
                if len(members) == 0:
                    continue
                sub_cost = D2[np.ix_(members, members)] @ base[members]
                best = members[int(np.argmin(sub_cost))]
                if best != medoids[ci]:
                    medoids[ci] = best
                    changed = True
            if not changed:
                break
        assign = np.argmin(D2[medoids], axis=0)
        u = np.array([base[assign == ci].sum() for ci in range(k)], dtype=np.float64)
        u = np.maximum(u, 1e-12)
        u /= u.sum()
        return medoids, u
'''

CTRL4A_CLUSTER_IMPL = '''    def reduce(self, k, base, bias):
        """Control 4a: Strong-competent multi-state PAM k-medoids + analytic-gradient L-BFGS reweighting."""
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

        medoids = [int(np.argmin(D2 @ p_bar))]
        min_d = D2[medoids[0]].copy()
        while len(medoids) < k:
            cand = int(np.argmax(min_d * p_bar))
            if cand in medoids:
                cand = next(i for i in range(F) if i not in medoids)
            medoids.append(cand)
            min_d = np.minimum(min_d, D2[cand])
        medoids = np.array(medoids, dtype=np.int64)
        for _ in range(15):
            assign = np.argmin(D2[medoids], axis=0)
            changed = False
            for ci in range(k):
                members = np.where(assign == ci)[0]
                if len(members) == 0:
                    continue
                sub_cost = D2[np.ix_(members, members)] @ p_bar[members]
                best = members[int(np.argmin(sub_cost))]
                if best != medoids[ci]:
                    medoids[ci] = best
                    changed = True
            if not changed:
                break

        Mf = np.einsum("sf,fnc->snc", p, X)
        df = X[None, :, :, :] - Mf[:, None, :, :]
        Af = np.einsum("sf,sfn->sn", p, np.linalg.norm(df, axis=-1))
        Df = np.einsum("sf,sfic,sfjc->sij", p, df, df)
        Hf = p @ C
        V = np.trace(Df, axis1=1, axis2=2)
        J = np.sum(Hf * (1.0 - Hf), axis=1)

        Xs, Cs, bs = X[medoids], C[medoids], bias[:, medoids]
        assign = np.argmin(D2[medoids], axis=0)
        u0 = np.array([base[assign == ci].sum() for ci in range(k)], dtype=np.float64)
        u0 = np.maximum(u0, 1e-4 / k)
        u0 /= u0.sum()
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
        return medoids, u
'''

PROTOTYPE_CLUSTER_IMPL = '''    def reduce(self, k, base, bias):
        """Independent Role-B prototype solver (multi-state RKHS coreset + swap + L-BFGS)."""
        from scipy.optimize import minimize, nnls
        k = int(k)
        n = len(self.trajectory.template)
        X = np.asarray(self.trajectory.coordinates, dtype=np.float64).reshape(-1, n, 3)
        C = np.asarray(self.selection, dtype=np.float64)
        base = np.asarray(base, dtype=np.float64)
        bias = np.asarray(bias, dtype=np.float64)
        F = X.shape[0]
        S = bias.shape[0]

        p = bias * base[None, :]
        Z_full = p.sum(axis=1)
        p /= Z_full[:, None]
        b_tilde = bias / Z_full[:, None]

        Mf = np.einsum("sf,fnc->snc", p, X)
        df = X[None, :, :, :] - Mf[:, None, :, :]
        Af = np.einsum("sf,sfn->sn", p, np.linalg.norm(df, axis=-1))
        Df = np.einsum("sf,sfic,sfjc->sij", p, df, df)
        Hf = p @ C
        V = np.trace(Df, axis1=1, axis2=2)
        J = np.sum(Hf * (1.0 - Hf), axis=1)

        wM, wA, wD, wH = 1.0 / 0.0216**2, 1.0 / 0.0219**2, 1.0 / 0.0364**2, 1.0 / 0.0908**2
        wZ = 0.05 * (wM + wA + wD + wH)

        K = np.zeros((F, F), dtype=np.float64)
        for s in range(S):
            bt = b_tilde[s]
            dx = X - Mf[s][None, :, :]
            dx_flat = dx.reshape(F, 3 * n)
            GM = (dx_flat @ dx_flat.T) / V[s]
            norms = np.linalg.norm(dx, axis=-1) - Af[s][None, :]
            GA = (norms @ norms.T) / V[s]
            cross = np.einsum("fnc,gnd->fgcd", dx, dx)
            G_raw = np.sum(cross * cross, axis=(2, 3))
            gD = G_raw @ p[s]
            d2 = float(p[s] @ gD)
            GD = (G_raw - gD[:, None] - gD[None, :] + d2) / (V[s] * V[s])
            dC = C - Hf[s][None, :]
            GH = (dC @ dC.T) / J[s]
            dZ = bt - 1.0
            K += (bt[:, None] * bt[None, :]) * (wM * GM + wA * GA + wD * GD + wH * GH) + wZ * np.outer(dZ, dZ)

        K = 0.5 * (K + K.T)
        eigvals, eigvecs = np.linalg.eigh(K)
        keep = eigvals > 1e-11 * max(float(eigvals[-1]), 1.0)
        Phi = (np.sqrt(eigvals[keep])[:, None]) * eigvecs[:, keep].T
        col_n2 = np.sum(Phi * Phi, axis=0)

        def solve_simplex(sel):
            A = Phi[:, sel]
            lam = np.sqrt(np.mean(np.sum(A * A, axis=0)) + 1.0) * 50.0
            A_aug = np.vstack([A, np.full((1, len(sel)), lam)])
            b_aug = np.zeros(A.shape[0] + 1)
            b_aug[-1] = lam
            w, _ = nnls(A_aug, b_aug)
            sw = w.sum()
            return (w / sw) if sw > 0 else np.full(len(sel), 1.0 / len(sel))

        selected = [int(np.argmin(col_n2))]
        u_sel = np.array([1.0])
        while len(selected) < k:
            r = Phi[:, selected] @ u_sel
            dots = r @ Phi
            r2 = float(r @ r)
            diff2 = r2 - 2.0 * dots + col_n2
            num = r2 - dots
            alpha = np.clip(num / np.maximum(diff2, 1e-18), 0.0, 1.0)
            new_err = r2 - 2.0 * alpha * num + (alpha ** 2) * diff2
            new_err[selected] = np.inf
            selected.append(int(np.argmin(new_err)))
            u_sel = solve_simplex(selected)

        sel_arr = np.array(selected, dtype=np.int64)
        u_sel = solve_simplex(sel_arr)
        cur_obj = float(np.sum((Phi[:, sel_arr] @ u_sel) ** 2))
        in_sel = np.zeros(F, dtype=bool)
        in_sel[sel_arr] = True

        for _ in range(3):
            improved = False
            for pos in np.argsort(u_sel):
                old_f = sel_arr[pos]
                r_wo = Phi[:, sel_arr] @ u_sel - u_sel[pos] * Phi[:, old_f]
                w_p = max(float(u_sel[pos]), 1.0 / k)
                cand_err = np.sum(r_wo ** 2) + 2.0 * w_p * (r_wo @ Phi) + (w_p ** 2) * col_n2
                cand_err[in_sel] = np.inf
                n_try = min(6, F - k)
                if n_try <= 0:
                    continue
                top_cands = np.argpartition(cand_err, max(0, n_try - 1))[:n_try]
                best_cand, best_val, best_w = -1, cur_obj - 1e-10, None
                for cand in top_cands:
                    if in_sel[cand]:
                        continue
                    trial = sel_arr.copy()
                    trial[pos] = cand
                    w_try = solve_simplex(trial)
                    val = float(np.sum((Phi[:, trial] @ w_try) ** 2))
                    if val < best_val:
                        best_val, best_cand, best_w = val, int(cand), w_try
                if best_cand >= 0:
                    in_sel[old_f] = False
                    in_sel[best_cand] = True
                    sel_arr[pos] = best_cand
                    u_sel = best_w
                    cur_obj = best_val
                    improved = True
            if not improved:
                break

        Xs, Cs, bs = X[sel_arr], C[sel_arr], bias[:, sel_arr]
        u0 = np.maximum(u_sel, 1e-4 / k)
        u0 /= u0.sum()
        th0 = np.log(u0)
        th0 -= th0.mean()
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
        return sel_arr, u
'''

CTRL4B_CLUSTER_IMPL = PROTOTYPE_CLUSTER_IMPL.replace(
    "bias = np.asarray(bias, dtype=np.float64)",
    "bias = np.ones((1, len(base)), dtype=np.float64)",
)


def make_edited_file(src_path: pathlib.Path, impl_text: str) -> str:
    raw = src_path.read_text(encoding="utf-8")
    marker = "    # EDIT BELOW\n"
    idx = raw.index(marker) + len(marker)
    return raw[:idx] + impl_text


def run_control(name: str, setup_fn):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"ctrl_{name}_") as tmp:
        tmp_path = pathlib.Path(tmp)
        ws = tmp_path / "workspace"
        logs = tmp_path / "logs"
        logs.mkdir()
        shutil.copytree(ENV_DIR, ws)
        setup_fn(ws)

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
        reward = (logs / "reward.txt").read_text().strip() if (logs / "reward.txt").exists() else "MISSING"
        res_path = logs / "results.json"
        res = json.loads(res_path.read_text()) if res_path.exists() else {}
        shutil.copy2(res_path, OUT_DIR / f"{name}_results.json") if res_path.exists() else None
        print(f"\n--- Control: {name} | reward={reward} | rc={proc.returncode} ---")
        if proc.stdout.strip():
            print(proc.stdout.strip())
        if proc.stderr.strip():
            print("STDERR:", proc.stderr.strip()[:400])
        if res:
            c = res.get("counts", {})
            print(f"  counts: total={c.get('total')} pass={c.get('pass')} fail={c.get('fail')} runtime={res.get('runtime_sec')}s rss={res.get('peak_rss_mib')}MiB")
            failed_fams = {k: v for k, v in res.get("families", {}).items() if v.get("fail", 0) > 0}
            print(f"  failed_families ({len(failed_fams)}): {failed_fams}")
        return reward, res


def main():
    controls = [
        ("ctrl1_nop", lambda ws: None),
        (
            "ctrl2_standalone_bypass",
            lambda ws: (
                (ws / "trajectory.py").write_text(make_edited_file(ENV_DIR / "trajectory.py", PROFILES_IMPL)),
                (ws / "cluster.py").write_text(make_edited_file(ENV_DIR / "cluster.py", CTRL3_CLUSTER_IMPL)),
                (ws / "pipeline.py").write_text((ENV_DIR / "pipeline.py").read_text() + "\n# bypass edit\n"),
            ),
        ),
        (
            "ctrl3_decoupled_kmedoids_base",
            lambda ws: (
                (ws / "trajectory.py").write_text(make_edited_file(ENV_DIR / "trajectory.py", PROFILES_IMPL)),
                (ws / "cluster.py").write_text(make_edited_file(ENV_DIR / "cluster.py", CTRL3_CLUSTER_IMPL)),
            ),
        ),
        (
            "ctrl4a_strong_medoid_reweight",
            lambda ws: (
                (ws / "trajectory.py").write_text(make_edited_file(ENV_DIR / "trajectory.py", PROFILES_IMPL)),
                (ws / "cluster.py").write_text(make_edited_file(ENV_DIR / "cluster.py", CTRL4A_CLUSTER_IMPL)),
            ),
        ),
        (
            "ctrl4b_strong_single_state_coreset",
            lambda ws: (
                (ws / "trajectory.py").write_text(make_edited_file(ENV_DIR / "trajectory.py", PROFILES_IMPL)),
                (ws / "cluster.py").write_text(make_edited_file(ENV_DIR / "cluster.py", CTRL4B_CLUSTER_IMPL)),
            ),
        ),
        (
            "role_b_independent_prototype",
            lambda ws: (
                (ws / "trajectory.py").write_text(make_edited_file(ENV_DIR / "trajectory.py", PROFILES_IMPL)),
                (ws / "cluster.py").write_text(make_edited_file(ENV_DIR / "cluster.py", PROTOTYPE_CLUSTER_IMPL)),
            ),
        ),
    ]

    summary = {}
    for name, fn in controls:
        rew, res = run_control(name, fn)
        summary[name] = {
            "reward": rew,
            "counts": res.get("counts"),
            "runtime_sec": res.get("runtime_sec"),
            "peak_rss_mib": res.get("peak_rss_mib"),
            "quantitative": res.get("quantitative", {}),
        }
    (OUT_DIR / "controls_summary.json").write_text(json.dumps(summary, indent=2))
    print("\nSaved summary to", OUT_DIR / "controls_summary.json")


if __name__ == "__main__":
    main()
