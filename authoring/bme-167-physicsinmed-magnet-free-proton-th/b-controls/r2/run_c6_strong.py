"""Control 6: Strong all-K continuous relaxation + iterated thermal + carryover & swap local search."""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from run_r2_controls import ENV_DIR, IMAGE, OUT_DIR, SIMUPT_EXACT_BODY, SVB_EXACT_BODY, TESTS_DIR, write_editable

OPT_C6_BODY = """        return _strong_allk_planner(case, beams)


def _strong_allk_planner(case, beams):
    import math
    from scipy.optimize import minimize

    n, g = case["gates"].shape
    r = case["ranges"].shape[1]
    gr = g * r
    s_cnt, k_cnt, v_cnt = beams.shape
    live = np.asarray(case["live"], dtype=np.int64)
    stage = np.asarray(case["stage"], dtype=np.int64)
    lab = np.asarray(case["lab"], dtype=np.int64)
    gates = np.asarray(case["gates"], dtype=np.float64)
    delay = np.asarray(case["delay"], dtype=np.float64)
    dwell = np.asarray(case["dwell"], dtype=np.float64)
    origin = np.asarray(case["origin"], dtype=np.float64)
    loss = np.asarray(case["loss"], dtype=np.float64)
    beta = np.asarray(case["beta"], dtype=np.float64)
    fill = np.asarray(case["fill"], dtype=np.int64)
    cap = int(case["capacity"][0])

    tmask = lab == 0
    dmask = lab == 1
    emask = lab == 2
    n_t = int(np.sum(tmask))
    n_d = int(np.sum(dmask))
    d95_idx = int(0.95 * n_t)

    stages_present = sorted(np.unique(stage).tolist())
    is_three_pass = (stages_present == [0, 1, 2]) and (n >= 30)
    path_slots = [np.flatnonzero(live[s]) for s in range(s_cnt)]

    if not is_three_pass:
        ids = np.arange(n, dtype=np.int64) * gr
        A = np.column_stack([beams[:, ids[i]][:, tmask].ravel() for i in range(n)])
        w0, _ = np.linalg.lstsq(A, np.full(s_cnt * n_t, 10.0), rcond=None)[:2]
        q = np.clip(np.round(w0 * 8.0).astype(np.int64), 0, 20)
        return ids, q * 0.125

    # Tree nodes
    node_map = {}
    nodes = []
    for i in range(n):
        sc = tuple(np.flatnonzero(live[:, i]).tolist())
        key = (int(stage[i]), sc)
        if key not in node_map:
            node_map[key] = len(nodes)
            nodes.append({"stage": int(stage[i]), "scens": sc, "slots": [], "fill": 0, "children": []})
        nid = node_map[key]
        nodes[nid]["slots"].append(i)
        nodes[nid]["fill"] += int(fill[i])

    p0_nodes = [nid for nid, nd in enumerate(nodes) if nd["stage"] == 0]
    p1_nodes = [nid for nid, nd in enumerate(nodes) if nd["stage"] == 1]
    p2_nodes = [nid for nid, nd in enumerate(nodes) if nd["stage"] == 2]
    root = p0_nodes[0]
    for n1 in p1_nodes:
        nodes[root]["children"].append(n1)
        s1 = set(nodes[n1]["scens"])
        for n2 in p2_nodes:
            if set(nodes[n2]["scens"]).issubset(s1):
                nodes[n1]["children"].append(n2)

    # Step 1: Continuous L-BFGS-B over ALL K = N*G*R columns!
    # Approximate nominal thermal attenuation per pass: pass 0 ~ 0.90, pass 1 ~ 0.78, pass 2 ~ 0.78
    slot_of_k = np.repeat(np.arange(n), gr)
    r_of_k = np.tile(np.arange(r), n * g)
    stage_of_k = stage[slot_of_k]
    loss_of_k = loss[slot_of_k, r_of_k]
    beta_of_k = beta[slot_of_k, r_of_k]

    approx_h = np.where(stage_of_k == 0, 1.0, np.where(stage_of_k == 1, 2.2, 2.4))
    trans_k = np.exp(-beta_of_k * approx_h)  # (K,)
    live_k = live[:, slot_of_k].astype(np.float64)  # (S, K)
    eff_t_k = beams[:, :, tmask] * (live_k * trans_k[None, :])[:, :, None]  # (S, K, n_t)
    eff_d_k = beams[:, :, dmask] * (live_k * trans_k[None, :])[:, :, None]  # (S, K, n_d)
    p0_k = (stage_of_k == 0).astype(np.float64)
    p01_k = (stage_of_k <= 1).astype(np.float64)

    # Reshape for fast BLAS matmuls: (S*n_t, K)
    Mt = eff_t_k.transpose(0, 2, 1).reshape(s_cnt * n_t, k_cnt)
    Md = eff_d_k.transpose(0, 2, 1).reshape(s_cnt * n_d, k_cnt)
    inv_st = 1.0 / (s_cnt * n_t)
    inv_sd = 1.0 / (s_cnt * n_d)

    # Compute node slot masks in K-space
    node_k_slices = [np.concatenate([np.arange(i * gr, (i + 1) * gr) for i in nd["slots"]]) for nd in nodes]

    # Target node charge bounds (continuous carryover optimization directly in L-BFGS-B!)
    # Express node budgets as soft constraint: total path fluence = total fill, and carryover <= cap - next_fill
    def allk_obj_grad(x):
        d2 = (Mt @ x).reshape(s_cnt, n_t)
        d0 = (Mt @ (x * p0_k)).reshape(s_cnt, n_t)
        d1 = (Mt @ (x * p01_k)).reshape(s_cnt, n_t)
        bd = (Md @ x).reshape(s_cnt, n_d)

        r2 = d2 - 10.0
        rm = d2 - np.mean(d2, axis=0, keepdims=True)
        r0 = d0 - (10.0 / 3.0)
        r1 = d1 - (20.0 / 3.0)

        val = (
            12.0 * float(np.mean(r2 ** 2))
            + 300.0 * float(np.mean(rm ** 2))
            + 0.10 * float(np.mean(bd ** 2))
            + 12.0 * 0.5 * (float(np.mean(r0 ** 2)) + float(np.mean(r1 ** 2)))
            + 0.08 * float(np.sum((loss_of_k * x) ** 2))
        )
        g_d2 = (24.0 * inv_st * r2 + 600.0 * inv_st * rm).reshape(-1)
        g_d0 = (12.0 * inv_st * r0).reshape(-1)
        g_d1 = (12.0 * inv_st * r1).reshape(-1)
        g_bd = (0.20 * inv_sd * bd).reshape(-1)

        grad = Mt.T @ g_d2 + (Mt.T @ g_d0) * p0_k + (Mt.T @ g_d1) * p01_k + Md.T @ g_bd + 0.16 * (loss_of_k ** 2) * x

        # Path charge conservation: sum_i x_i along each path == total_fill * 0.125
        node_sums = np.array([float(np.sum(x[ks])) for ks in node_k_slices])
        # Carryover penalties
        c0_cont = nodes[root]["fill"] * 0.125 - node_sums[root]
        max_c0_cont = (cap - max(nodes[n1]["fill"] for n1 in p1_nodes)) * 0.125
        if c0_cont < 0.0:
            val += 200.0 * c0_cont ** 2
            grad[node_k_slices[root]] -= 400.0 * c0_cont
        elif c0_cont > max_c0_cont:
            diff = c0_cont - max_c0_cont
            val += 200.0 * diff ** 2
            grad[node_k_slices[root]] -= 400.0 * diff

        for n1 in p1_nodes:
            c1_cont = c0_cont + nodes[n1]["fill"] * 0.125 - node_sums[n1]
            max_c1_cont = (cap - max(nodes[n2]["fill"] for n2 in nodes[n1]["children"])) * 0.125
            if c1_cont < 0.0:
                val += 200.0 * c1_cont ** 2
                grad[node_k_slices[root]] -= 400.0 * c1_cont
                grad[node_k_slices[n1]] -= 400.0 * c1_cont
            elif c1_cont > max_c1_cont:
                diff = c1_cont - max_c1_cont
                val += 200.0 * diff ** 2
                grad[node_k_slices[root]] -= 400.0 * diff
                grad[node_k_slices[n1]] -= 400.0 * diff
            for n2 in nodes[n1]["children"]:
                rem2 = c1_cont + nodes[n2]["fill"] * 0.125 - node_sums[n2]
                val += 300.0 * rem2 ** 2
                grad[node_k_slices[root]] -= 600.0 * rem2
                grad[node_k_slices[n1]] -= 600.0 * rem2
                grad[node_k_slices[n2]] -= 600.0 * rem2
        return val, grad

    x0 = np.full(k_cnt, 0.28 / gr, dtype=np.float64)
    res = minimize(allk_obj_grad, x0, method="L-BFGS-B", jac=True, bounds=[(0.0, 2.5)] * k_cnt, options={"maxiter": 90})
    x_sol = res.x.reshape(n, gr)

    # Extract best (g, r) per slot from continuous all-K solution + integer carryovers
    local_idx = np.argmax(x_sol, axis=1).astype(np.int64)
    w_slot = np.sum(x_sol, axis=1)
    ids = np.arange(n, dtype=np.int64) * gr + local_idx

    # Determine integer carryovers c0, c1 closest to continuous solution
    max_c0 = min(nodes[root]["fill"], cap - max(nodes[n1]["fill"] for n1 in p1_nodes))
    c0_raw = nodes[root]["fill"] - float(np.sum(w_slot[nodes[root]["slots"]])) * 8.0
    c0 = int(np.clip(round(c0_raw), 0, max_c0))
    c1 = {}
    for n1 in p1_nodes:
        max_c1 = min(c0 + nodes[n1]["fill"], cap - max(nodes[n2]["fill"] for n2 in nodes[n1]["children"]))
        c1_raw = c0 + nodes[n1]["fill"] - float(np.sum(w_slot[nodes[n1]["slots"]])) * 8.0
        c1[n1] = int(np.clip(round(c1_raw), 0, max_c1))

    B = {root: nodes[root]["fill"] - c0}
    for n1 in p1_nodes:
        B[n1] = c0 + nodes[n1]["fill"] - c1[n1]
        for n2 in nodes[n1]["children"]:
            B[n2] = c1[n1] + nodes[n2]["fill"]

    # Step 2: Refine continuous weights on selected N columns with 3 outer exact-thermal iterations
    w_cont = np.clip(w_slot, 0.0, 2.5)
    trans = np.ones((s_cnt, n), dtype=np.float64)
    for outer in range(3):
        for s in range(s_cnt):
            h, last = 0.0, 0.0
            for i in path_slots[s]:
                gi, ri = divmod(int(local_idx[i]), r)
                end = origin[i] + gates[i, gi] + delay[i, ri] + dwell[i]
                h *= math.exp(-(end - last) / 28000.0)
                last = end
                trans[s, i] = math.exp(-beta[i, ri] * h)
                h += loss[i, ri] * w_cont[i]

        eff_t = np.zeros((s_cnt, n, n_t), dtype=np.float64)
        eff_d = np.zeros((s_cnt, n, n_d), dtype=np.float64)
        for s in range(s_cnt):
            for i in path_slots[s]:
                eff_t[s, i] = trans[s, i] * beams[s, ids[i]][tmask]
                eff_d[s, i] = trans[s, i] * beams[s, ids[i]][dmask]
        Mt_n = eff_t.transpose(0, 2, 1).reshape(s_cnt * n_t, n)
        Md_n = eff_d.transpose(0, 2, 1).reshape(s_cnt * n_d, n)
        p0_m = (stage == 0).astype(np.float64)
        p01_m = (stage <= 1).astype(np.float64)
        ls_n = loss[np.arange(n), local_idx % r]

        def ref_obj_grad(wv):
            d2 = (Mt_n @ wv).reshape(s_cnt, n_t)
            d0 = (Mt_n @ (wv * p0_m)).reshape(s_cnt, n_t)
            d1 = (Mt_n @ (wv * p01_m)).reshape(s_cnt, n_t)
            bd = (Md_n @ wv).reshape(s_cnt, n_d)
            r2 = d2 - 10.0
            rm = d2 - np.mean(d2, axis=0, keepdims=True)
            r0 = d0 - (10.0 / 3.0)
            r1 = d1 - (20.0 / 3.0)
            val = (
                12.0 * float(np.mean(r2 ** 2))
                + 350.0 * float(np.mean(rm ** 2))
                + 0.08 * float(np.mean(bd ** 2))
                + 12.0 * 0.5 * (float(np.mean(r0 ** 2)) + float(np.mean(r1 ** 2)))
                + 0.05 * float(np.sum((ls_n * wv) ** 2))
            )
            g_d2 = (24.0 * inv_st * r2 + 700.0 * inv_st * rm).reshape(-1)
            g_d0 = (12.0 * inv_st * r0).reshape(-1)
            g_d1 = (12.0 * inv_st * r1).reshape(-1)
            g_bd = (0.16 * inv_sd * bd).reshape(-1)
            grad = Mt_n.T @ g_d2 + (Mt_n.T @ g_d0) * p0_m + (Mt_n.T @ g_d1) * p01_m + Md_n.T @ g_bd + 0.10 * (ls_n ** 2) * wv
            for nid, nd in enumerate(nodes):
                sl = nd["slots"]
                df = float(np.sum(wv[sl])) - B[nid] * 0.125
                val += 120.0 * df * df
                grad[sl] += 240.0 * df
            return val, grad

        res2 = minimize(ref_obj_grad, w_cont, method="L-BFGS-B", jac=True, bounds=[(0.0, 2.5)] * n, options={"maxiter": 60})
        w_cont = res2.x

    # Exact largest-remainder quantization per node
    q = np.zeros(n, dtype=np.int64)
    for nid, nd in enumerate(nodes):
        sl = nd["slots"]
        raw = np.clip(w_cont[sl] * 8.0, 0.0, 20.0)
        qi = np.floor(raw).astype(np.int64)
        rem = B[nid] - int(np.sum(qi))
        if rem > 0:
            for idx in np.argsort(-(raw - qi)):
                if rem == 0:
                    break
                if qi[idx] < 20:
                    qi[idx] += 1
                    rem -= 1
            while rem > 0:
                for idx in range(len(sl)):
                    if rem == 0:
                        break
                    if qi[idx] < 20:
                        qi[idx] += 1
                        rem -= 1
        elif rem < 0:
            for idx in np.argsort(raw - qi):
                if rem == 0:
                    break
                if qi[idx] > 0:
                    qi[idx] -= 1
                    rem += 1
            while rem < 0:
                for idx in range(len(sl)):
                    if rem == 0:
                        break
                    if qi[idx] > 0:
                        qi[idx] -= 1
                        rem += 1
        q[sl] = qi

    # Step 3: Exact nonlinear thermal coordinate descent (gate/range + intra-node swaps)
    def eval_plan(cur_ids, cur_q):
        w = cur_q * 0.125
        C = np.zeros((3, s_cnt, v_cnt), dtype=np.float64)
        peak_h = 0.0
        for s in range(s_cnt):
            h = 0.0
            last = 0.0
            for i in path_slots[s]:
                c = int(cur_ids[i]) - i * gr
                gi, ri = divmod(c, r)
                end = origin[i] + gates[i, gi] + delay[i, ri] + dwell[i]
                h *= math.exp(-(end - last) / 28000.0)
                last = end
                wi = w[i]
                fl = wi * math.exp(-beta[i, ri] * h)
                C[stage[i]:, s] += fl * beams[s, cur_ids[i]]
                h += loss[i, ri] * wi
                if h > peak_h:
                    peak_h = h
        T = C[2][:, tmask]
        B_d = C[2][:, dmask]
        E_d = C[2][:, emask]
        t_rms = float(np.sqrt(np.mean((T - 10.0) ** 2)))
        m_rms = float(np.sqrt(np.mean((T - np.mean(T, axis=0, keepdims=True)) ** 2)))
        d_rms = float(np.sqrt(np.mean(B_d ** 2)))
        e0 = C[0][:, tmask] - (10.0 / 3.0)
        e1 = C[1][:, tmask] - (20.0 / 3.0)
        i_rms = float(np.sqrt(0.5 * (np.mean(e0 ** 2) + np.mean(e1 ** 2))))
        pen = 0.0
        if np.max(T) > 12.8:
            pen += 30.0 * (float(np.max(T)) - 12.8) ** 2
        if np.max(E_d) > 8.8:
            pen += 30.0 * (float(np.max(E_d)) - 8.8) ** 2
        if np.max(B_d) > 9.4:
            pen += 30.0 * (float(np.max(B_d)) - 9.4) ** 2
        for s in range(s_cnt):
            ts = np.sort(T[s])[::-1]
            if ts[d95_idx] < 8.0:
                pen += 20.0 * (8.0 - float(ts[d95_idx])) ** 2
            v95 = float(np.sum(T[s] >= 9.5) * 100.0 / n_t)
            if v95 < 70.0:
                pen += 0.25 * (70.0 - v95) ** 2
        obj = (
            (t_rms / 0.44) ** 2
            + (m_rms / 0.075) ** 2
            + (d_rms / 4.55) ** 2
            + (i_rms / 0.36) ** 2
            + (peak_h / 3.55) ** 2
            + 20.0 * max(0.0, t_rms - 0.45) ** 2
            + 200.0 * max(0.0, m_rms - 0.079) ** 2
            + 4.0 * max(0.0, d_rms - 4.70) ** 2
            + 25.0 * max(0.0, i_rms - 0.37) ** 2
            + 12.0 * max(0.0, peak_h - 3.70) ** 2
            + pen
        )
        return obj

    best_obj = eval_plan(ids, q)
    for sweep in range(3):
        improved = False
        for i in range(n):
            if q[i] == 0:
                continue
            cur_id = ids[i]
            best_id = cur_id
            for c in range(gr):
                cand = i * gr + c
                if cand == cur_id:
                    continue
                ids[i] = cand
                obj = eval_plan(ids, q)
                if obj < best_obj - 1e-7:
                    best_obj = obj
                    best_id = cand
                    improved = True
            ids[i] = best_id

        for nid, nd in enumerate(nodes):
            sl = nd["slots"]
            m = len(sl)
            for a in range(m):
                ia = sl[a]
                if q[ia] == 0:
                    continue
                for b in range(m):
                    if a == b:
                        continue
                    ib = sl[b]
                    if q[ib] >= 20:
                        continue
                    q[ia] -= 1
                    q[ib] += 1
                    obj = eval_plan(ids, q)
                    if obj < best_obj - 1e-7:
                        best_obj = obj
                        improved = True
                        if q[ia] == 0:
                            break
                    else:
                        q[ia] += 1
                        q[ib] -= 1
        if not improved:
            break
    return ids, q * 0.125
"""


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="bme167_ctrl_c6_") as tmp:
        ws = Path(tmp) / "workspace"
        logs = Path(tmp) / "logs"
        logs.mkdir()
        shutil.copytree(ENV_DIR, ws)
        write_editable(ws / "TimeCalculation/SVB.py", SVB_EXACT_BODY)
        write_editable(ws / "Simulations/SimuPT.py", SIMUPT_EXACT_BODY)
        write_editable(ws / "WeightOptimisation/Optimisation.py", OPT_C6_BODY)

        t0 = time.perf_counter()
        proc = subprocess.run(
            [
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
            ],
            capture_output=True,
            text=True,
            timeout=650,
        )
        dt = time.perf_counter() - t0
        reward = (logs / "reward.txt").read_text().strip() if (logs / "reward.txt").exists() else "MISSING"
        results = json.loads((logs / "results.json").read_text()) if (logs / "results.json").exists() else {}
        (OUT_DIR / "c6_strong_allk_qp_swap_results.json").write_text(json.dumps(results, indent=2) + "\n")
        print(f"[c6_strong_allk_qp_swap] reward={reward} counts={results.get('counts')} elapsed={dt:.1f}s")
        for c in results.get("cases", []):
            if c["family"] == "family_10_pooled_and_resource":
                print(" ", c["name"], "passed=", c["passed"], c["details"])
            elif c["family"].startswith("family_0") and int(c["family"][7:9]) >= 4:
                d = c["details"]
                if "error" in d:
                    print(f"  {c['name']:5s}: ERROR {d['error']}")
                else:
                    print(f"  {c['name']:5s}: ok={c['passed']} charge={d['charge_ok']} safe={d['safety_ok']} T={d['target']:.4f} M={d['motion']:.4f} D={d['distal']:.4f} I={d['interim']:.4f} H={d['heat']:.4f} t={d['elapsed_sec']:.1f}s")


if __name__ == "__main__":
    main()
