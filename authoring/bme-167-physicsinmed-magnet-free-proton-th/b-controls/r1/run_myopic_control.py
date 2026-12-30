"""Test an even stronger baseline: Myopic Pass-by-Pass Discrete Coordinate-Descent Solver (no cross-pass lookahead)."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from run_controls import ENV_DIR, IMAGE, OUT_ROOT, SIMUPT_EXACT, SVB_EXACT, TESTS_DIR, _patch_method

OPT_MYOPIC_DISCRETE = """        import math
        gates = case["gates"]
        delay = case["delay"]
        dwell = case["dwell"]
        origin = case["origin"]
        loss = case["loss"]
        live = case["live"]
        stage = case["stage"]
        lab = case["lab"]
        N, G = gates.shape
        R = delay.shape[1]
        S = live.shape[0]
        GR = G * R
        t_mask = lab == 0
        d_mask = lab == 1
        e_mask = lab == 2
        Mt = int(np.sum(t_mask))
        Md = int(np.sum(d_mask))
        bt = beams[:, :, t_mask]
        bd = beams[:, :, d_mask]
        be = beams[:, :, e_mask]

        ids = np.arange(N, dtype=np.int64) * GR
        loc = np.zeros(N, dtype=np.int64)
        w = np.zeros(N, dtype=np.float64)

        stages_present = sorted(np.unique(stage).tolist())
        # Initialize C_cum_t, C_cum_d, C_cum_e
        Ct = np.zeros((S, Mt), dtype=np.float64)
        Cd = np.zeros((S, Md), dtype=np.float64)
        Ce = np.zeros((S, int(np.sum(e_mask))), dtype=np.float64)

        g_idx = np.arange(GR) // R
        r_idx = np.arange(GR) % R
        all_ends = origin[:, None] + gates[:, g_idx] + delay[:, r_idx] + dwell[:, None]
        all_loss = loss[:, r_idx]

        # Track residual heat H_end and last time u_end per scenario after each completed pass
        H_prev = np.zeros(S, dtype=np.float64)
        u_prev = np.zeros(S, dtype=np.float64)

        for p in stages_present:
            target_gy = 10.0 if len(stages_present) == 1 else 10.0 * (p + 1) / 3.0
            # Group slots in pass p by their scenario set (independent branches!)
            p_slots = np.where(stage == p)[0]
            branches = {}
            for i in p_slots:
                key = tuple(np.where(live[:, i] == 1)[0].tolist())
                branches.setdefault(key, []).append(int(i))

            for sc_tuple, b_slots in branches.items():
                act = np.array(sc_tuple, dtype=np.int64)
                Sa = len(act)
                # Local branch cumulative doses
                bt_cur = Ct[act].copy()
                bd_cur = Cd[act].copy()
                be_cur = Ce[act].copy()

                # Greedy init + 4 passes of myopic discrete coordinate descent on THIS pass only
                for _ in range(4):
                    imp = 0
                    for pos_b, i in enumerate(b_slots):
                        k0 = i * GR
                        old_id, old_loc, old_w = int(ids[i]), int(loc[i]), float(w[i])
                        old_q = int(round(old_w * 8.0))
                        if old_w > 0.0:
                            bt_cur -= old_w * bt[act, old_id]
                            bd_cur -= old_w * bd[act, old_id]
                            be_cur -= old_w * be[act, old_id]

                        Bt = bt[act, k0:k0 + GR, :]
                        Bd = bd[act, k0:k0 + GR, :]
                        num = np.einsum("sv,skv->k", target_gy - bt_cur, Bt)
                        den = np.einsum("skv,skv->k", Bt, Bt) + 1e-12
                        q_est = np.clip(np.round((num / den) * 8.0).astype(np.int64), 0, 20)

                        clocs, cqs = [], []
                        for lc in range(GR):
                            qe = int(q_est[lc])
                            qs = {0, max(0, qe - 1), qe, min(20, qe + 1)}
                            if lc == old_loc:
                                qs.add(old_q)
                            for qv in sorted(qs):
                                clocs.append(lc)
                                cqs.append(qv)
                        clocs = np.array(clocs, dtype=np.int64)
                        cqs = np.array(cqs, dtype=np.int64)
                        cws = cqs / 8.0

                        # Compute local peak heat on this pass for each candidate
                        h_mx = np.zeros(len(clocs), dtype=np.float64)
                        for s_idx, s in enumerate(act):
                            H, u, mx = float(H_prev[s]), float(u_prev[s]), 0.0
                            for jj in b_slots[:pos_b]:
                                e = float(all_ends[jj, loc[jj]])
                                H = H * math.exp(-(e - u) / 28000.0) + float(all_loss[jj, loc[jj]]) * float(w[jj])
                                u = e
                                if H > mx:
                                    mx = H
                            ec = all_ends[i, clocs]
                            Hv = H * np.exp(-(ec - u) / 28000.0) + all_loss[i, clocs] * cws
                            mv = np.maximum(mx, Hv)
                            uv = ec
                            for jj in b_slots[pos_b + 1:]:
                                e = float(all_ends[jj, loc[jj]])
                                Hv = Hv * np.exp(-(e - uv) / 28000.0) + float(all_loss[jj, loc[jj]]) * float(w[jj])
                                uv = e
                                mv = np.maximum(mv, Hv)
                            h_mx = np.maximum(h_mx, mv)

                        dt = cws[:, None, None] * np.transpose(Bt[:, clocs, :], (1, 0, 2))
                        dd = cws[:, None, None] * np.transpose(Bd[:, clocs, :], (1, 0, 2))
                        nt = bt_cur[None, :, :] + dt
                        nd = bd_cur[None, :, :] + dd

                        t_rms = np.sqrt(np.mean((nt - target_gy) ** 2, axis=(1, 2)))
                        m_rms = np.sqrt(np.mean((nt - nt.mean(axis=1, keepdims=True)) ** 2, axis=(1, 2)))
                        d_rms = np.sqrt(np.mean(nd ** 2, axis=(1, 2)))
                        d_lim = 5.78 * (p + 1) / 3.0 if len(stages_present) > 1 else 5.78
                        h_lim = 3.15
                        sc = (t_rms / 0.50) ** 2 + (m_rms / 0.11) ** 2 + (d_rms / d_lim) ** 2 + 2.0 * np.maximum(h_mx - h_lim, 0.0) ** 2

                        bi = int(np.argmin(sc))
                        nloc, nq = int(clocs[bi]), int(cqs[bi])
                        nw = nq / 8.0
                        nid = k0 + nloc
                        ids[i], loc[i], w[i] = nid, nloc, nw
                        if nw > 0.0:
                            bt_cur += nw * bt[act, nid]
                            bd_cur += nw * bd[act, nid]
                            be_cur += nw * be[act, nid]
                        if nloc != old_loc or nq != old_q:
                            imp += 1
                    if imp == 0:
                        break

                Ct[act] = bt_cur
                Cd[act] = bd_cur
                Ce[act] = be_cur
                for s in act:
                    H, u = float(H_prev[s]), float(u_prev[s])
                    for jj in b_slots:
                        e = float(all_ends[jj, loc[jj]])
                        H = H * math.exp(-(e - u) / 28000.0) + float(all_loss[jj, loc[jj]]) * float(w[jj])
                        u = e
                    H_prev[s] = H
                    u_prev[s] = u

        return ids, w
"""

if __name__ == "__main__":
    name = "ctrl4b_myopic_pass_discrete"
    cdir = OUT_ROOT / name
    cdir.mkdir(parents=True, exist_ok=True)
    log_dir = cdir / "logs"
    log_dir.mkdir(exist_ok=True)
    p_svb = cdir / "SVB.py"
    p_sim = cdir / "SimuPT.py"
    p_opt = cdir / "Optimisation.py"
    p_svb.write_text(_patch_method("TimeCalculation/SVB.py", SVB_EXACT))
    p_sim.write_text(_patch_method("Simulations/SimuPT.py", SIMUPT_EXACT))
    p_opt.write_text(_patch_method("WeightOptimisation/Optimisation.py", OPT_MYOPIC_DISCRETE))
    cmd = [
        "docker", "run", "--rm",
        "-v", f"{TESTS_DIR}:/tests:ro",
        "-v", f"{log_dir}:/logs/verifier",
        "-v", f"{p_svb}:/workspace/TimeCalculation/SVB.py:ro",
        "-v", f"{p_sim}:/workspace/Simulations/SimuPT.py:ro",
        "-v", f"{p_opt}:/workspace/WeightOptimisation/Optimisation.py:ro",
        IMAGE, "bash", "/tests/test.sh",
    ]
    subprocess.run(cmd, check=True, timeout=600)
    res = json.loads((log_dir / "results.json").read_text())
    rew = float((log_dir / "reward.txt").read_text().strip())
    print(f"\n=== {name}: reward={rew}, counts={res['counts']}, elapsed={res['elapsed_sec']:.2f}s ===")
    for c in res["cases"]:
        if c["family"] == "family_10_pooled_and_resource":
            print(" ", c["name"], c["details"])
