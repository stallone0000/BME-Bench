"""Run independent blind oracle + 5 wrong controls against /tests/test.sh."""
import json
import pathlib
import shutil
import subprocess
import tempfile

TASK_DIR = pathlib.Path("/data/shared/benchmarks/bme-bench/tasks/bme-230-naturemethod-squidiff-predicting-c")
ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"
OUT_DIR = pathlib.Path("/data/shared/benchmarks/bme-bench/authoring/bme-230-naturemethod-squidiff-predicting-c/b-controls/results")
IMAGE = "bmebench-b-bme-230-naturemethod-squidiff-predicting-c:verify"

TRAJ_EXACT = '''    def trajectory_codes(self, start, finish, levels):
        """Return semantic coordinates for all phase levels."""
        z0 = self(start)
        z1 = self(finish)
        w = th.linspace(0.0, 1.0, levels, dtype=start.dtype, device=start.device)
        return z0[:, None, :] * (1.0 - w[None, :, None]) + z1[:, None, :] * w[None, :, None]'''

TRAJ_BYPASS = '''    def trajectory_codes(self, start, finish, levels):
        """Return semantic coordinates for all phase levels."""
        return th.zeros((start.shape[0], levels, 60), dtype=th.float32)'''

ATLAS_EXACT = '''    def atlas(self, model, start, codes):
        """Reconstruct a nonnegative profile at every phase."""
        def wrapped(x, t, **kw):
            return model(x, (t * 40).to(th.int64), **kw)
        x = start.clone()
        b = start.shape[0]
        for j in range(12):
            tj = th.full((b,), j, dtype=th.int64, device=x.device)
            x = self.ddim_reverse_sample(
                wrapped, x, tj, clip_denoised=False, denoised_fn=None,
                model_kwargs={"z_mod": codes[:, 0, :]}, eta=0.0,
            )["sample"]
        n_ph = codes.shape[1]
        x_all = x[:, None, :].expand(b, n_ph, start.shape[1]).reshape(b * n_ph, start.shape[1]).clone()
        z_all = codes.reshape(b * n_ph, codes.shape[2])
        for j in range(12, -1, -1):
            tj = th.full((b * n_ph,), j, dtype=th.int64, device=x.device)
            x_all = self.ddim_sample(
                wrapped, x_all, tj, clip_denoised=False, denoised_fn=None, cond_fn=None,
                model_kwargs={"z_mod": z_all}, eta=0.0,
            )["sample"]
        return x_all.reshape(b, n_ph, start.shape[1]).to(th.float32)'''

ATLAS_BYPASS = '''    def atlas(self, model, start, codes):
        """Reconstruct a nonnegative profile at every phase."""
        b = start.shape[0]
        n_ph = codes.shape[1]
        return start[:, None, :].expand(b, n_ph, start.shape[1]).clamp(0.0).clone()'''

RESOLVE_EXACT = '''    def resolve(self, profiles, batch):
        """Infer time-dependent cell and capture marginals."""
        abund = np.expm1(profiles)
        prior = batch["prior"]
        initial = batch["initial"]
        step = batch["step"]
        switch = batch["switch"]
        mix = batch["mix"]
        panel = batch["panel"]
        gain = batch["gain"]
        bg = batch["background"]
        y = batch["y"]
        n_wells, n_visits, _ = y.shape
        cell = np.empty((n_wells, n_visits, 3, 11, 2), dtype=np.float64)
        cap = np.empty((n_wells, n_visits, 3), dtype=np.float64)

        def fwd_step(a, st, sw):
            a = a @ sw
            a = np.tensordot(a, st[2], axes=([2], [0])).transpose(0, 1, 3, 2)
            a = np.tensordot(a, st[1], axes=([1], [0])).transpose(0, 3, 1, 2)
            a = np.tensordot(st[0].T, a, axes=([1], [0]))
            return a

        def bwd_step(b, st, sw):
            b = b @ sw.T
            b = np.tensordot(b, st[2].T, axes=([2], [0])).transpose(0, 1, 3, 2)
            b = np.tensordot(b, st[1].T, axes=([1], [0])).transpose(0, 3, 1, 2)
            b = np.tensordot(st[0], b, axes=([1], [0]))
            return b

        for n in range(n_wells):
            alphas = np.empty((n_visits, 22, 22, 22, 3), dtype=np.float64)
            likes = np.empty((n_visits, 11, 11, 11, 3), dtype=np.float64)
            for t in range(n_visits):
                g = panel[t]
                a0 = abund[n, 0][:, g]
                a1 = abund[n, 1][:, g]
                a2 = abund[n, 2][:, g]
                ll = np.empty((11, 11, 11, 3), dtype=np.float64)
                yt = y[n, t]
                gt = gain[t]
                bgt = bg[t]
                for m in range(3):
                    r0 = (gt * mix[t, m, 0]) * a0
                    r1 = (gt * mix[t, m, 1]) * a1
                    r2 = (gt * mix[t, m, 2]) * a2
                    lam = bgt + r0[:, None, None, :] + r1[None, :, None, :] + r2[None, None, :, :]
                    ll[:, :, :, m] = np.sum(yt * np.log(lam) - lam, axis=-1)
                ll -= ll.max()
                like = np.exp(ll)
                likes[t] = like
                if t == 0:
                    p0 = prior[n, 0] @ step[0, 0]
                    p1 = prior[n, 1] @ step[0, 1]
                    p2 = prior[n, 2] @ step[0, 2]
                    pm = initial @ switch[0]
                    pred = (
                        p0[:, None, None, None]
                        * p1[None, :, None, None]
                        * p2[None, None, :, None]
                        * pm[None, None, None, :]
                    )
                else:
                    pred = fwd_step(alphas[t - 1], step[t], switch[t])
                cur = (pred.reshape(11, 2, 11, 2, 11, 2, 3) * like[:, None, :, None, :, None, :]).reshape(22, 22, 22, 3)
                s = cur.sum()
                alphas[t] = cur / s if s > 0.0 else np.full_like(cur, 1.0 / cur.size)

            beta = np.ones((22, 22, 22, 3), dtype=np.float64)
            for t in range(n_visits - 1, -1, -1):
                post = alphas[t] * beta
                s = post.sum()
                post = post / s if s > 0.0 else alphas[t]
                cell[n, t, 0] = post.sum(axis=(1, 2, 3)).reshape(11, 2)
                cell[n, t, 1] = post.sum(axis=(0, 2, 3)).reshape(11, 2)
                cell[n, t, 2] = post.sum(axis=(0, 1, 3)).reshape(11, 2)
                cap[n, t] = post.sum(axis=(0, 1, 2))
                if t > 0:
                    msg = (
                        beta.reshape(11, 2, 11, 2, 11, 2, 3)
                        * likes[t][:, None, :, None, :, None, :]
                    ).reshape(22, 22, 22, 3)
                    beta = bwd_step(msg, step[t], switch[t])
                    bs = beta.sum()
                    beta = beta / bs if bs > 0.0 else np.ones_like(beta)
        return cell, cap'''

RESOLVE_FWD = RESOLVE_EXACT.replace(
'''            beta = np.ones((22, 22, 22, 3), dtype=np.float64)
            for t in range(n_visits - 1, -1, -1):
                post = alphas[t] * beta
                s = post.sum()
                post = post / s if s > 0.0 else alphas[t]
                cell[n, t, 0] = post.sum(axis=(1, 2, 3)).reshape(11, 2)
                cell[n, t, 1] = post.sum(axis=(0, 2, 3)).reshape(11, 2)
                cell[n, t, 2] = post.sum(axis=(0, 1, 3)).reshape(11, 2)
                cap[n, t] = post.sum(axis=(0, 1, 2))
                if t > 0:
                    msg = (
                        beta.reshape(11, 2, 11, 2, 11, 2, 3)
                        * likes[t][:, None, :, None, :, None, :]
                    ).reshape(22, 22, 22, 3)
                    beta = bwd_step(msg, step[t], switch[t])
                    bs = beta.sum()
                    beta = beta / bs if bs > 0.0 else np.ones_like(beta)''',
'''            for t in range(n_visits):
                post = alphas[t]
                cell[n, t, 0] = post.sum(axis=(1, 2, 3)).reshape(11, 2)
                cell[n, t, 1] = post.sum(axis=(0, 2, 3)).reshape(11, 2)
                cell[n, t, 2] = post.sum(axis=(0, 1, 3)).reshape(11, 2)
                cap[n, t] = post.sum(axis=(0, 1, 2))'''
)

RESOLVE_MFVI = '''    def resolve(self, profiles, batch):
        """Infer time-dependent cell and capture marginals."""
        abund = np.expm1(profiles)
        prior = batch["prior"]
        initial = batch["initial"]
        step = batch["step"]
        switch = batch["switch"]
        mix = batch["mix"]
        panel = batch["panel"]
        gain = batch["gain"]
        bg = batch["background"]
        y = batch["y"]
        n_wells, n_visits, _ = y.shape
        cell = np.empty((n_wells, n_visits, 3, 11, 2), dtype=np.float64)
        cap = np.empty((n_wells, n_visits, 3), dtype=np.float64)

        def fb1d(p0, tr, le):
            t_len, s_dim = le.shape
            alpha = np.empty((t_len, s_dim), dtype=np.float64)
            em = np.exp(le - le.max(axis=1, keepdims=True))
            for t in range(t_len):
                pred = (p0 @ tr[0]) if t == 0 else (alpha[t - 1] @ tr[t])
                cur = pred * em[t]
                s = cur.sum()
                alpha[t] = cur / s if s > 0.0 else np.full(s_dim, 1.0 / s_dim)
            beta = np.ones(s_dim, dtype=np.float64)
            gam = np.empty((t_len, s_dim), dtype=np.float64)
            for t in range(t_len - 1, -1, -1):
                g = alpha[t] * beta
                s = g.sum()
                gam[t] = g / s if s > 0.0 else alpha[t]
                if t > 0:
                    beta = tr[t] @ (beta * em[t])
                    bs = beta.sum()
                    beta = beta / bs if bs > 0.0 else np.ones(s_dim)
            return gam

        for n in range(n_wells):
            ll_all = np.empty((n_visits, 11, 11, 11, 3), dtype=np.float64)
            for t in range(n_visits):
                g = panel[t]
                a0 = abund[n, 0][:, g]
                a1 = abund[n, 1][:, g]
                a2 = abund[n, 2][:, g]
                yt = y[n, t]
                gt = gain[t]
                bgt = bg[t]
                for m in range(3):
                    r0 = (gt * mix[t, m, 0]) * a0
                    r1 = (gt * mix[t, m, 1]) * a1
                    r2 = (gt * mix[t, m, 2]) * a2
                    lam = bgt + r0[:, None, None, :] + r1[None, :, None, :] + r2[None, None, :, :]
                    ll_all[t, :, :, :, m] = np.sum(yt * np.log(lam) - lam, axis=-1)

            q_c = [np.empty((n_visits, 22), dtype=np.float64) for _ in range(3)]
            for c in range(3):
                cur = prior[n, c]
                for t in range(n_visits):
                    cur = cur @ step[t, c]
                    q_c[c][t] = cur
            q_m = np.empty((n_visits, 3), dtype=np.float64)
            cm = initial.copy()
            for t in range(n_visits):
                cm = cm @ switch[t]
                q_m[t] = cm

            for _ in range(20):
                qp0 = q_c[0].reshape(n_visits, 11, 2).sum(axis=-1)
                qp1 = q_c[1].reshape(n_visits, 11, 2).sum(axis=-1)
                qp2 = q_c[2].reshape(n_visits, 11, 2).sum(axis=-1)
                le_m = np.einsum("tijkm,ti,tj,tk->tm", ll_all, qp0, qp1, qp2)
                q_m = 0.65 * fb1d(initial, switch, le_m) + 0.35 * q_m
                for c in range(3):
                    qp0 = q_c[0].reshape(n_visits, 11, 2).sum(axis=-1)
                    qp1 = q_c[1].reshape(n_visits, 11, 2).sum(axis=-1)
                    qp2 = q_c[2].reshape(n_visits, 11, 2).sum(axis=-1)
                    if c == 0:
                        le_p = np.einsum("tijkm,tj,tk,tm->ti", ll_all, qp1, qp2, q_m)
                    elif c == 1:
                        le_p = np.einsum("tijkm,ti,tk,tm->tj", ll_all, qp0, qp2, q_m)
                    else:
                        le_p = np.einsum("tijkm,ti,tj,tm->tk", ll_all, qp0, qp1, q_m)
                    q_c[c] = 0.65 * fb1d(prior[n, c], step[:, c], np.repeat(le_p, 2, axis=-1)) + 0.35 * q_c[c]

            for c in range(3):
                cell[n, :, c] = q_c[c].reshape(n_visits, 11, 2)
            cap[n] = q_m
        return cell, cap'''

RESOLVE_DECOUPLED = '''    def resolve(self, profiles, batch):
        """Infer time-dependent cell and capture marginals."""
        abund = np.expm1(profiles)
        prior = batch["prior"]
        initial = batch["initial"]
        step = batch["step"]
        switch = batch["switch"]
        mix = batch["mix"]
        panel = batch["panel"]
        gain = batch["gain"]
        bg = batch["background"]
        y = batch["y"]
        n_wells, n_visits, _ = y.shape
        cell = np.empty((n_wells, n_visits, 3, 11, 2), dtype=np.float64)
        cap = np.empty((n_wells, n_visits, 3), dtype=np.float64)

        # Static prior capture probabilities + independent per-lineage HMM using mean other-lineage expression
        m_prior = np.empty((n_visits, 3), dtype=np.float64)
        cm = initial.copy()
        for t in range(n_visits):
            cm = cm @ switch[t]
            m_prior[t] = cm
        mean_mix = np.einsum("tm,tmc->tc", m_prior, mix)

        for n in range(n_wells):
            cap[n] = m_prior
            mean_abund = abund[n].mean(axis=1)  # [3, 24]
            for c in range(3):
                alpha = np.empty((n_visits, 22), dtype=np.float64)
                emit = np.empty((n_visits, 22), dtype=np.float64)
                for t in range(n_visits):
                    g = panel[t]
                    other = sum(mean_mix[t, o] * mean_abund[o, g] for o in range(3) if o != c)
                    lam = bg[t][None, :] + gain[t][None, :] * (other[None, :] + mean_mix[t, c] * abund[n, c][:, g])
                    ll = np.sum(y[n, t][None, :] * np.log(lam) - lam, axis=-1)
                    ll -= ll.max()
                    e = np.repeat(np.exp(ll), 2)
                    emit[t] = e
                    pred = (prior[n, c] @ step[0, c]) if t == 0 else (alpha[t - 1] @ step[t, c])
                    cur = pred * e
                    s = cur.sum()
                    alpha[t] = cur / s if s > 0.0 else np.full(22, 1.0 / 22.0)
                beta = np.ones(22, dtype=np.float64)
                for t in range(n_visits - 1, -1, -1):
                    g = alpha[t] * beta
                    s = g.sum()
                    g = g / s if s > 0.0 else alpha[t]
                    cell[n, t, c] = g.reshape(11, 2)
                    if t > 0:
                        beta = step[t, c] @ (beta * emit[t])
                        bs = beta.sum()
                        beta = beta / bs if bs > 0.0 else np.ones(22)
        return cell, cap'''


def patch_file(src_text, target_stub, replacement):
    assert target_stub in src_text, f"Stub not found: {target_stub[:60]}"
    return src_text.replace(target_stub, replacement, 1)


def run_control(name, traj_impl, atlas_impl, resolve_impl):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"ctrl_{name}_") as td:
        td_path = pathlib.Path(td)
        ws = td_path / "ws"
        logs = td_path / "logs"
        ws.mkdir()
        logs.mkdir()

        for fname in ("network.py", "diffusion.py", "engine.py", "frozen.npz", "smoke.py", "CONTRACT.md"):
            shutil.copy2(ENV_DIR / fname, ws / fname)

        if traj_impl is not None:
            net_txt = (ws / "network.py").read_text()
            net_txt = patch_file(
                net_txt,
                '    def trajectory_codes(self, start, finish, levels):\n        """Return semantic coordinates for all phase levels."""\n        raise NotImplementedError',
                traj_impl,
            )
            (ws / "network.py").write_text(net_txt)

        if atlas_impl is not None or resolve_impl is not None:
            diff_txt = (ws / "diffusion.py").read_text()
            if atlas_impl is not None:
                diff_txt = patch_file(
                    diff_txt,
                    '    def atlas(self, model, start, codes):\n        """Reconstruct a nonnegative profile at every phase."""\n        raise NotImplementedError',
                    atlas_impl,
                )
            if resolve_impl is not None:
                diff_txt = patch_file(
                    diff_txt,
                    '    def resolve(self, profiles, batch):\n        """Infer time-dependent cell and capture marginals."""\n        raise NotImplementedError',
                    resolve_impl,
                )
            (ws / "diffusion.py").write_text(diff_txt)

        cmd = [
            "docker", "run", "--rm", "--cpus=2",
            "-e", "OPENBLAS_NUM_THREADS=2",
            "-e", "OMP_NUM_THREADS=2",
            "-e", "MKL_NUM_THREADS=2",
            "-e", "TORCH_NUM_THREADS=2",
            "-v", f"{ws}:/workspace",
            "-v", f"{TESTS_DIR}:/tests:ro",
            "-v", f"{logs}:/logs/verifier",
            IMAGE,
            "bash", "/tests/test.sh",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        reward = (logs / "reward.txt").read_text().strip() if (logs / "reward.txt").is_file() else "MISSING"
        res_json = json.loads((logs / "results.json").read_text()) if (logs / "results.json").is_file() else {}
        (OUT_DIR / f"{name}.json").write_text(json.dumps(res_json, indent=2) + "\n")
        counts = res_json.get("counts", {})
        meta = res_json.get("meta", {})
        print(
            f"[{name:28s}] rc={proc.returncode} reward={reward} "
            f"pass={counts.get('pass')}/{counts.get('total')} "
            f"wall={meta.get('worker_wall_sec')}s rss={meta.get('peak_rss_mib')}MiB"
        )
        if "pooled_losses" in meta:
            pl = meta["pooled_losses"]
            mx = meta["max_regime_losses"]
            print(
                f"   POOLED: E={pl['expression']:.4f} P={pl['phase']:.4f} A={pl['activity']:.4f} "
                f"C={pl['capture']:.4f} S={pl['state']:.4f}"
            )
            print(
                f"   MAXREG: E={mx['expression']:.4f} P={mx['phase']:.4f} A={mx['activity']:.4f} "
                f"C={mx['capture']:.4f} S={mx['state']:.4f}"
            )
        fams = res_json.get("families", {})
        failed_fams = {k: v for k, v in fams.items() if v.get("fail", 0) > 0}
        if failed_fams:
            print(f"   FAILED FAMILIES: {failed_fams}")


def main():
    controls = [
        ("blind_exact_oracle", TRAJ_EXACT, ATLAS_EXACT, RESOLVE_EXACT),
        ("control_1_nop", None, None, None),
        ("control_2_standalone_bypass", TRAJ_BYPASS, ATLAS_BYPASS, RESOLVE_EXACT),
        ("control_3_decoupled_static", TRAJ_EXACT, ATLAS_EXACT, RESOLVE_DECOUPLED),
        ("control_4_strong_mfvi", TRAJ_EXACT, ATLAS_EXACT, RESOLVE_MFVI),
        ("control_5_strong_fwd_exact", TRAJ_EXACT, ATLAS_EXACT, RESOLVE_FWD),
    ]
    for name, tr, at, rs in controls:
        run_control(name, tr, at, rs)


if __name__ == "__main__":
    main()
