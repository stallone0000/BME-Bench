"""Round 1 independent wrong-control suite for bme-214-bioinformati-cabs-flex-standalone."""

import json
import pathlib
import shutil
import subprocess

TASK_DIR = pathlib.Path(
    "/data/shared/benchmarks/bme-bench/tasks/bme-214-bioinformati-cabs-flex-standalone"
)
ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"
OUT_DIR = pathlib.Path(
    "/data/shared/benchmarks/bme-bench/authoring/bme-214-bioinformati-cabs-flex-standalone/b-controls/r1-results"
)

TRAJ_PROFILES_IMPL = '''    def profiles(self, probabilities):
        """Exact structural profiles M, A, D."""
        probs = np.asarray(probabilities, dtype=np.float64)
        n_res = len(self.template)
        y = np.asarray(self.coordinates, dtype=np.float64).reshape(-1, n_res, 3)
        b_cnt = probs.shape[0]
        means = np.einsum("bf,fnd->bnd", probs, y)
        excursions = np.empty((b_cnt, n_res), dtype=np.float64)
        correlations = np.empty((b_cnt, n_res, n_res), dtype=np.float64)
        for b in range(b_cnt):
            w = probs[b]
            disp = y - means[b][None, :, :]
            excursions[b] = w @ np.sqrt(np.sum(disp * disp, axis=-1))
            sw = np.sqrt(np.maximum(w, 0.0))[:, None, None]
            wflat = (disp * sw).transpose(1, 0, 2).reshape(n_res, -1)
            correlations[b] = wflat @ wflat.T
        return means, excursions, correlations
'''

COMMON_HELPERS = '''

from scipy.optimize import brentq as _brentq


def _run_fractions(weights, bias):
    rem = np.asarray(weights, dtype=np.float64)
    rem = rem / rem.sum()
    cols, acts = [], []
    for alpha in (0.35, 0.48):
        for aff in bias:
            def bal(la):
                return float(rem @ (1.0 / (1.0 + np.exp(-la) / aff)) - alpha)
            la = _brentq(bal, -40.0, 40.0, xtol=1e-14)
            free = 1.0 / (1.0 + np.exp(la) * aff)
            cap = rem * (1.0 - free)
            rem = rem * free
            cols.append(cap / cap.sum())
            rem = rem / rem.sum()
            acts.append(la)
    return np.asarray(cols + [rem], dtype=np.float64), np.asarray(acts, dtype=np.float64)


def _compute_profiles(x_flat, probs):
    m = np.einsum("bf,fnd->bnd", probs, x_flat)
    b_cnt, n_res, _ = m.shape
    a = np.empty((b_cnt, n_res), dtype=np.float64)
    d = np.empty((b_cnt, n_res, n_res), dtype=np.float64)
    for b in range(b_cnt):
        w = probs[b]
        disp = x_flat - m[b][None, :, :]
        a[b] = w @ np.sqrt(np.sum(disp * disp, axis=-1))
        sw = np.sqrt(np.maximum(w, 0.0))[:, None, None]
        wflat = (disp * sw).transpose(1, 0, 2).reshape(n_res, -1)
        d[b] = wflat @ wflat.T
    return m, a, d


def _solve_simplex_qp(gram_sub, rep_ids, rep_mass, n_iter=150):
    k = gram_sub.shape[0]
    r_cnt = len(rep_mass)
    u = np.zeros(k, dtype=np.float64)
    for r in range(r_cnt):
        m = rep_ids == r
        u[m] = rep_mass[r] / m.sum()
    lip = float(np.linalg.norm(gram_sub, 2)) * 2.0 + 1e-12
    y = u.copy()
    tf = 1.0
    for _ in range(n_iter):
        grad = 2.0 * (gram_sub @ y)
        u_new = y - grad / lip
        for r in range(r_cnt):
            m = rep_ids == r
            v = u_new[m]
            nr = v.size
            if nr == 1:
                u_new[m] = rep_mass[r]
                continue
            eps = min(1e-8, rep_mass[r] / (10.0 * nr))
            s_target = rep_mass[r] - nr * eps
            vs = np.sort(v - eps)[::-1]
            cssv = np.cumsum(vs) - s_target
            ind = np.arange(1, nr + 1)
            cond = vs - cssv / ind > 0
            rho = ind[cond][-1]
            theta = cssv[cond][-1] / float(rho)
            u_new[m] = np.maximum(v - eps - theta, 0.0) + eps
        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * tf * tf))
        if float((u_new - u) @ (u_new - y)) > 0:
            y = u_new.copy()
            tf = 1.0
        else:
            y = u_new + ((tf - 1.0) / t_next) * (u_new - u)
            tf = t_next
        u = u_new
    return u


def _build_gram(x_flat, contacts, base, bias, include_da=True, pass1_only=False, parallel_r0=False):
    f_cnt, n_res, _ = x_flat.shape
    s_cnt = bias.shape[0]
    if parallel_r0:
        w_list = []
        for s in range(s_cnt):
            ws = base * bias[s]
            w_list.append(ws / ws.sum())
        w_full = np.asarray(w_list, dtype=np.float64)
        phi = w_full / base[None, :]
        b_list = list(range(s_cnt))
    else:
        w_full, _ = _run_fractions(base, bias)
        phi = w_full / base[None, :]
        b_list = list(range(s_cnt)) if pass1_only else list(range(w_full.shape[0]))

    m_f, a_f, d_f = _compute_profiles(x_flat, w_full)
    h_f = w_full @ contacts
    bn = len(b_list)
    blocks = []
    if not parallel_r0:
        n_act = s_cnt if pass1_only else (w_full.shape[0] - 1)
        blocks.append((phi[:n_act, :] - 1.0) * (3.0 / (0.0134 * np.sqrt(n_act))))
    else:
        blocks.append((phi - 1.0) * (5.0 / np.sqrt(s_cnt)))

    for b in b_list:
        v_tr = max(float(np.trace(d_f[b])), 1e-12)
        j_sum = max(float(np.sum(h_f[b] * (1.0 - h_f[b]))), 1e-12)
        pb = phi[b]
        disp = x_flat - m_f[b][None, :, :]
        blocks.append(disp.reshape(f_cnt, -1).T * (pb[None, :] / (0.0715 * np.sqrt(bn * v_tr))))
        if include_da:
            norms = np.sqrt(np.sum(disp * disp, axis=-1))
            blocks.append((norms - a_f[b][None, :]).T * (pb[None, :] / (0.0537 * np.sqrt(bn * v_tr))))
            d_fr = np.einsum("fid,fjd->fij", disp, disp) - d_f[b][None, :, :]
            d_mat = d_fr.reshape(f_cnt, -1) * (pb[:, None] / (0.0871 * np.sqrt(bn) * v_tr))
            us, ss, _ = np.linalg.svd(d_mat, full_matrices=False)
            keep = min(18, len(ss))
            blocks.append((us[:, :keep] * ss[:keep]).T)
        c_mat = (contacts - h_f[b][None, :]) * (pb[:, None] / (0.1684 * np.sqrt(bn * j_sum)))
        uc, sc, _ = np.linalg.svd(c_mat, full_matrices=False)
        keep_c = min(20, len(sc))
        blocks.append((uc[:, :keep_c] * sc[:keep_c]).T)

    g = np.vstack(blocks)
    gram = g.T @ g
    ev, evec = np.linalg.eigh(gram)
    pos = ev > 1e-12
    g_red = (evec[:, pos] * np.sqrt(ev[pos])[None, :]).T
    return g_red, gram


def _fw_select(g_red, gram, r_cnt, t_cnt, rep_mass, k, global_simplex=False):
    f_cnt = r_cnt * t_cnt
    if global_simplex:
        selected = [int(np.argmin(np.diag(gram)))]
        mass_all = np.array([1.0], dtype=np.float64)
        for _ in range(1, k):
            sel_arr = np.array(selected, dtype=int)
            u_cur = _solve_simplex_qp(
                gram[np.ix_(sel_arr, sel_arr)], np.zeros(len(sel_arr), dtype=int), mass_all, n_iter=60
            )
            g_cur = g_red[:, sel_arr] @ u_cur
            d_r = g_red - g_cur[:, None]
            num = -(d_r.T @ g_cur)
            den = np.sum(d_r * d_r, axis=0) + 1e-15
            t_opt = np.clip(num / den, 0.0, 1.0)
            scores = 2.0 * t_opt * (d_r.T @ g_cur) + (t_opt ** 2) * den
            scores[sel_arr] = np.inf
            selected.append(int(np.argmin(scores)))
        ids = np.array(selected, dtype=int)
        u = _solve_simplex_qp(gram[np.ix_(ids, ids)], np.zeros(k, dtype=int), mass_all, n_iter=150)
        return ids, u

    selected = []
    for r in range(r_cnt):
        sl = np.arange(r * t_cnt, (r + 1) * t_cnt)
        selected.append(int(sl[int(np.argmin(np.diag(gram)[sl]))]))
    for _ in range(r_cnt, k):
        sel_arr = np.array(selected, dtype=int)
        u_cur = _solve_simplex_qp(gram[np.ix_(sel_arr, sel_arr)], sel_arr // t_cnt, rep_mass, n_iter=60)
        g_cur = g_red[:, sel_arr] @ u_cur
        scores = np.full(f_cnt, np.inf)
        for r in range(r_cnt):
            m_sel = (sel_arr // t_cnt) == r
            g_r = (g_red[:, sel_arr[m_sel]] @ u_cur[m_sel]) / rep_mass[r]
            d_r = g_red[:, r * t_cnt:(r + 1) * t_cnt] - g_r[:, None]
            num = -(d_r.T @ g_cur)
            den = np.sum(d_r * d_r, axis=0) + 1e-15
            t_opt = np.clip(num / den, 0.0, rep_mass[r])
            scores[r * t_cnt:(r + 1) * t_cnt] = 2.0 * t_opt * (d_r.T @ g_cur) + (t_opt ** 2) * den
        scores[sel_arr] = np.inf
        selected.append(int(np.argmin(scores)))
    ids = np.array(selected, dtype=int)
    u = _solve_simplex_qp(gram[np.ix_(ids, ids)], ids // t_cnt, rep_mass, n_iter=150)
    return ids, u
'''

CONTROL_CLUSTER_IMPLS = {
    "standalone_bypass": '''    def reduce(self, k, base, bias):
        import pipeline
        orig = pipeline.fractions
        pipeline.fractions = lambda w, b: orig(w, b)
        ids = np.arange(k, dtype=int)
        u = np.ones(k, dtype=float) / k
        return ids, u
''',
    "r0_parallel_reweight": '''    def reduce(self, k, base, bias):
        """Archived Round-0 winning strategy: static parallel reweighting without serial depletion or replica mass."""
        r_cnt, t_cnt, n_res, _ = self.trajectory.coordinates.shape
        x_flat = self.trajectory.coordinates.reshape(r_cnt * t_cnt, n_res, 3)
        g_red, gram = _build_gram(x_flat, self.selection, base, bias, include_da=True, parallel_r0=True)
        return _fw_select(g_red, gram, r_cnt, t_cnt, np.array([1.0]), k, global_simplex=True)
''' + COMMON_HELPERS,
    "r0_parallel_with_repmass": '''    def reduce(self, k, base, bias):
        """Round-0 parallel reweighting patched with replica mass (still lacks 2-pass serial depletion & activity)."""
        r_cnt, t_cnt, n_res, _ = self.trajectory.coordinates.shape
        x_flat = self.trajectory.coordinates.reshape(r_cnt * t_cnt, n_res, 3)
        rep_mass = np.array([base[r * t_cnt:(r + 1) * t_cnt].sum() for r in range(r_cnt)], dtype=np.float64)
        g_red, gram = _build_gram(x_flat, self.selection, base, bias, include_da=True, parallel_r0=True)
        return _fw_select(g_red, gram, r_cnt, t_cnt, rep_mass, k, global_simplex=False)
''' + COMMON_HELPERS,
    "strong_kmedoids_full5qp": '''    def reduce(self, k, base, bias):
        """Strong classical baseline: weighted k-medoids per replica + full 5-axis 2-pass simplex QP."""
        r_cnt, t_cnt, n_res, _ = self.trajectory.coordinates.shape
        f_cnt = r_cnt * t_cnt
        x_flat = self.trajectory.coordinates.reshape(f_cnt, n_res, 3)
        rep_mass = np.array([base[r * t_cnt:(r + 1) * t_cnt].sum() for r in range(r_cnt)], dtype=np.float64)
        kr = np.ones(r_cnt, dtype=int)
        rem_k = k - r_cnt
        if rem_k > 0:
            ideal = rep_mass * rem_k
            add = np.floor(ideal).astype(int)
            kr += add
            left = rem_k - int(add.sum())
            if left > 0:
                for idx in np.argsort(-(ideal - add))[:left]:
                    kr[idx] += 1
        for r in range(r_cnt):
            if kr[r] > t_cnt:
                ex = kr[r] - t_cnt
                kr[r] = t_cnt
                for r2 in range(r_cnt):
                    take = min(ex, t_cnt - kr[r2])
                    kr[r2] += take
                    ex -= take

        xf = x_flat.reshape(f_cnt, -1)
        xf = (xf - xf.mean(0)) / (xf.std() + 1e-9)
        cf = (self.selection - self.selection.mean(0)) / (self.selection.std() + 1e-9)
        bf = np.log(bias.T)
        bf = (bf - bf.mean(0)) / (bf.std() + 1e-9)
        feat = np.hstack([xf * 0.5, cf * 0.4, bf * 0.9])

        ids = []
        for r in range(r_cnt):
            sl = slice(r * t_cnt, (r + 1) * t_cnt)
            fr = feat[sl]
            br = base[sl]
            chosen = [int(np.argmax(br))]
            for _ in range(1, kr[r]):
                d2 = np.min([np.sum((fr - fr[c]) ** 2, axis=1) for c in chosen], axis=0)
                d2[chosen] = -1.0
                chosen.append(int(np.argmax(d2 * br)))
            chosen = np.array(chosen, dtype=int)
            for _ in range(5):
                dists = np.stack([np.sum((fr - fr[c]) ** 2, axis=1) for c in chosen], axis=0)
                labels = np.argmin(dists, axis=0)
                for j in range(kr[r]):
                    members = np.where(labels == j)[0]
                    if len(members) == 0:
                        continue
                    sub = fr[members]
                    wsub = br[members]
                    mean_v = (wsub[:, None] * sub).sum(0) / wsub.sum()
                    best = int(members[int(np.argmin(np.sum((sub - mean_v) ** 2, axis=1)))])
                    if best not in chosen:
                        chosen[j] = best
            ids.extend((r * t_cnt + chosen).tolist())
        ids = np.array(ids, dtype=int)
        _, gram = _build_gram(x_flat, self.selection, base, bias, include_da=True, pass1_only=False)
        u = _solve_simplex_qp(gram[np.ix_(ids, ids)], ids // t_cnt, rep_mass, n_iter=150)
        return ids, u
''' + COMMON_HELPERS,
    "strong_mhl_quadrature": '''    def reduce(self, k, base, bias):
        """Strong coupled quadrature matching M, H, L across all 2S+1 stages & replica mass, omitting A and D."""
        r_cnt, t_cnt, n_res, _ = self.trajectory.coordinates.shape
        x_flat = self.trajectory.coordinates.reshape(r_cnt * t_cnt, n_res, 3)
        rep_mass = np.array([base[r * t_cnt:(r + 1) * t_cnt].sum() for r in range(r_cnt)], dtype=np.float64)
        g_red, gram = _build_gram(x_flat, self.selection, base, bias, include_da=False, pass1_only=False)
        return _fw_select(g_red, gram, r_cnt, t_cnt, rep_mass, k)
''' + COMMON_HELPERS,
    "strong_pass1_only": '''    def reduce(self, k, base, bias):
        """Strong 5-observable coupled quadrature on Pass 1 only (ignoring Pass-2 serial depletion & residue)."""
        r_cnt, t_cnt, n_res, _ = self.trajectory.coordinates.shape
        x_flat = self.trajectory.coordinates.reshape(r_cnt * t_cnt, n_res, 3)
        rep_mass = np.array([base[r * t_cnt:(r + 1) * t_cnt].sum() for r in range(r_cnt)], dtype=np.float64)
        g_red, gram = _build_gram(x_flat, self.selection, base, bias, include_da=True, pass1_only=True)
        return _fw_select(g_red, gram, r_cnt, t_cnt, rep_mass, k)
''' + COMMON_HELPERS,
    "strong_linearized_5axis_quadrature": '''    def reduce(self, k, base, bias):
        """Ultra-strong competent baseline: full 5-axis 2-pass linearized Frank-Wolfe + replica-constrained FISTA (no exact nonlinear refinement/swap)."""
        r_cnt, t_cnt, n_res, _ = self.trajectory.coordinates.shape
        x_flat = self.trajectory.coordinates.reshape(r_cnt * t_cnt, n_res, 3)
        rep_mass = np.array([base[r * t_cnt:(r + 1) * t_cnt].sum() for r in range(r_cnt)], dtype=np.float64)
        g_red, gram = _build_gram(x_flat, self.selection, base, bias, include_da=True, pass1_only=False)
        return _fw_select(g_red, gram, r_cnt, t_cnt, rep_mass, k)
''' + COMMON_HELPERS,
}


def build_control_workspace(ctrl_name, ws_dir):
    if ws_dir.exists():
        shutil.rmtree(ws_dir)
    shutil.copytree(ENV_DIR, ws_dir)
    if ctrl_name == "nop":
        return

    marker = b"    # EDIT BELOW\n"
    traj_path = ws_dir / "trajectory.py"
    t_prefix = traj_path.read_bytes().split(marker, 1)[0] + marker
    traj_path.write_bytes(t_prefix + TRAJ_PROFILES_IMPL.encode("utf-8"))

    clust_path = ws_dir / "cluster.py"
    c_prefix = clust_path.read_bytes().split(marker, 1)[0] + marker
    impl = CONTROL_CLUSTER_IMPLS[ctrl_name]
    clust_path.write_bytes(c_prefix + impl.encode("utf-8"))


def run_control(ctrl_name):
    ws_dir = OUT_DIR / f"ws_{ctrl_name}"
    logs_dir = OUT_DIR / f"logs_{ctrl_name}"
    if logs_dir.exists():
        shutil.rmtree(logs_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)
    build_control_workspace(ctrl_name, ws_dir)

    cmd = [
        "docker", "run", "--rm", "--cpus=2",
        "-e", "OPENBLAS_NUM_THREADS=1",
        "-e", "OMP_NUM_THREADS=1",
        "-e", "MKL_NUM_THREADS=1",
        "-e", "TORCH_NUM_THREADS=1",
        "-v", f"{ws_dir}:/workspace:ro",
        "-v", f"{TESTS_DIR}:/tests:ro",
        "-v", f"{logs_dir}:/logs/verifier",
        "bmebench-b-bme-214-bioinformati-cabs-flex-standalone:verify",
        "bash", "/tests/test.sh",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=540)
    reward = (logs_dir / "reward.txt").read_text().strip()
    results = json.loads((logs_dir / "results.json").read_text())
    shutil.rmtree(ws_dir, ignore_errors=True)
    print(
        f"[{ctrl_name}] rc={res.returncode} reward={reward} "
        f"counts={results['counts']} elapsed={results.get('elapsed_sec')}s "
        f"pooled={results.get('metrics', {}).get('pooled')}",
        flush=True,
    )
    return ctrl_name, float(reward), results


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name in [
        "nop",
        "standalone_bypass",
        "r0_parallel_reweight",
        "r0_parallel_with_repmass",
        "strong_kmedoids_full5qp",
        "strong_mhl_quadrature",
        "strong_pass1_only",
        "strong_linearized_5axis_quadrature",
    ]:
        _, rew, res = run_control(name)
        summary[name] = {
            "reward": rew,
            "counts": res["counts"],
            "elapsed_sec": res.get("elapsed_sec"),
            "peak_rss_mib": res.get("peak_rss_mib"),
            "pooled": res.get("metrics", {}).get("pooled"),
            "families": res["families"],
        }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\nALL CONTROLS DONE.")


if __name__ == "__main__":
    main()
