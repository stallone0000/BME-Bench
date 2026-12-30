"""Rolling panel verifier."""
import argparse
import hashlib
import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
import numpy as np
from scipy.optimize import linear_sum_assignment

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TESTS_DIR)

import hidden_suite
import trusted_bridge

EXPECTED_SHAS = {
    "/workspace/bridge.py": "5ab93440c2401b3f40d6fd8ca0daa8f4fe99e31fdd9aed74c83dfd40e87a7734",
    "/workspace/engine.rs": "c6743c6ac4aa4cef2bfc93859daf2bf801a5472546cb5824c50697f4b60c0654",
}

# Exact CONTRACT.md thresholds (applied inclusively without rounding)
MIN_DONOR_RECALL = 0.80
MIN_ARI = 0.83
AXES = ("dosage_rms", "singlet_rms", "escape_rms", "doublet_loss", "pair_error")
REGIME_CAPS = {
    "Skew":        (.201, .225, .491, 2.60, .625),
    "Sibships":    (.192, .223, .451, 2.27, .565),
    "Coincidence": (.194, .238, .490, 2.57, .615),
    "Expression":  (.193, .208, .444, 2.04, .490),
    "Background":  (.197, .216, .500, 2.46, .565),
    "Compound":    (.198, .230, .470, 2.66, .640),
}
POOLED_CAPS = dict(zip(AXES, (.193, .219, .467, 2.39, .575)))
TOTAL_TIME_LIMIT_SEC = 600.0
MAX_MEMORY_MIB = 3072.0


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_workspace(root="/workspace"):
    snap = {}
    if not os.path.isdir(root):
        return snap
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d != "__pycache__"]
        for fn in filenames:
            if fn.endswith(".pyc"):
                continue
            p = os.path.join(dirpath, fn)
            rel = os.path.relpath(p, root)
            try:
                snap[rel] = sha256_file(p)
            except OSError:
                snap[rel] = "UNREADABLE"
    return snap


def compile_trusted_engine(workdir):
    src = os.path.join(TESTS_DIR, "trusted_engine.rs")
    exe = os.path.join(workdir, "trusted_project")
    subprocess.check_call(
        ["rustc", "--edition=2021", "-O", src, "-o", exe],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    return exe


def run_isolated_module(mode, module_src, data_dict, shapes, workdir, timeout_sec):
    """Run cluster.py or consensus.py alone in a fresh isolated directory and subprocess."""
    step_dir = tempfile.mkdtemp(prefix=f"iso_{mode}_", dir=workdir)
    io_dir = tempfile.mkdtemp(prefix=f"io_{mode}_", dir=workdir)
    try:
        mod_dst = os.path.join(step_dir, f"{mode}.py")
        shutil.copy2(module_src, mod_dst)
        in_npz = os.path.join(io_dir, "input.npz")
        out_bin = os.path.join(io_dir, "output.bin")
        meta_json = os.path.join(io_dir, "meta.json")
        np.savez(in_npz, **data_dict)

        env = {
            "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
            "HOME": step_dir,
            "TMPDIR": step_dir,
            "TEMP": step_dir,
            "TMP": step_dir,
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONHASHSEED": "0",
            "CUDA_VISIBLE_DEVICES": "",
        }
        worker = os.path.join(TESTS_DIR, "isolated_worker.py")
        proc = subprocess.run(
            [sys.executable, worker, mode, mod_dst, in_npz, out_bin, meta_json],
            cwd=step_dir,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout_sec,
        )
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()[-800:]
            raise RuntimeError(f"{mode} subprocess exited {proc.returncode}: {err}")

        with open(meta_json, "r", encoding="utf-8") as mf:
            meta = json.load(mf)

        raw = open(out_bin, "rb").read()
        expected_bytes = sum(int(np.prod(s)) * 8 for s in shapes)
        if len(raw) != expected_bytes:
            raise ValueError(f"{mode} output size mismatch: {len(raw)} vs {expected_bytes}")

        arrays = []
        offset = 0
        for s in shapes:
            count = int(np.prod(s))
            arr = np.frombuffer(raw, dtype="<f8", count=count, offset=offset).reshape(s).copy()
            arrays.append(arr)
            offset += count * 8
        return tuple(arrays), meta
    finally:
        shutil.rmtree(step_dir, ignore_errors=True)
        shutil.rmtree(io_dir, ignore_errors=True)


def compute_ari(C):
    """Exact ARI formula from CONTRACT.md."""
    C64 = np.asarray(C, dtype=np.int64)

    def B(x):
        return x * (x - 1) / 2.0

    J = float(np.sum(B(C64)))
    A = float(np.sum(B(C64.sum(axis=1))))
    D = float(np.sum(B(C64.sum(axis=0))))
    T = float(np.sum(C64))
    BT = B(T)
    if BT <= 0.0:
        return 0.0
    E = (A * D) / BT
    denom = 0.5 * (A + D) - E
    if denom == 0.0:
        return 1.0 if J == E else 0.0
    return (J - E) / denom


def pair_col_index(a, b, k):
    """Column index for unordered pair (a, b) with a < b in readout probability matrix."""
    x, y = (a, b) if a < b else (b, a)
    return k + x * k - (x * (x + 1)) // 2 + (y - x - 1)


def score_discovery(labels, exp):
    k = exp["k"]
    sing = ~exp["disc_is_dub"]
    true_d = exp["disc_d1"][sing]
    pred_l = np.asarray(labels, dtype=np.int64)[sing]
    C = np.zeros((k, k), dtype=np.int64)
    np.add.at(C, (true_d, pred_l), 1)
    row_ind, col_ind = linear_sum_assignment(-C)
    # row_ind is 0..k-1 in truth order; col_ind is the exact map p
    p = col_ind.astype(np.int64)
    row_sums = C.sum(axis=1)
    recalls = np.array([C[i, p[i]] / row_sums[i] for i in range(k)], dtype=np.float64)
    min_recall = float(recalls.min())
    ari = float(compute_ari(C))
    return p, min_recall, ari, recalls


def initial_stats(stats):
    w = stats["count"].shape[1] // 2
    return {key: np.hstack((x[:,w:], np.zeros_like(x[:,w:]))) for key,x in stats.items()}


def score_readout(dosage, probability, p, exp):
    k = exp["k"]
    mapped_dosage = dosage[p, :]
    dosage_rms = float(np.sqrt(np.mean((mapped_dosage - exp["true_dosage"]) ** 2)))

    sing_mask = ~exp["read_is_dub"]
    dub_mask = exp["read_is_dub"]

    # Singlet metrics
    true_sing_cols = p[exp["read_d1"][sing_mask]]
    p_sing = probability[sing_mask, true_sing_cols]
    singlet_rms = float(np.sqrt(np.mean((1-p_sing)**2)))
    leakage = probability[dub_mask,:k].sum(axis=1)
    escape_rms = float(np.sqrt(np.mean(leakage**2)))

    # Doublet metrics
    d1_dub = exp["read_d1"][dub_mask]
    d2_dub = exp["read_d2"][dub_mask]
    true_pair_cols = np.array(
        [pair_col_index(int(p[a]), int(p[b]), k) for a, b in zip(d1_dub, d2_dub)],
        dtype=np.int64,
    )
    p_dub = probability[dub_mask, true_pair_cols]
    doublet_loss = float(np.mean(-np.log(np.maximum(p_dub, 1e-12))))
    pred_pair_cols = k + np.argmax(probability[dub_mask, k:], axis=1)
    pair_error = float(np.mean(pred_pair_cols != true_pair_cols))

    return {
        "dosage_rms": dosage_rms,
        "singlet_rms": singlet_rms,
        "escape_rms": escape_rms,
        "doublet_loss": doublet_loss,
        "pair_error": pair_error,
    }


def add_case(cases, families, family, name, passed, detail="", metrics=None):
    rec = {"family": family, "name": name, "pass": bool(passed), "detail": detail}
    if metrics is not None:
        rec["metrics"] = metrics
    cases.append(rec)
    fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
    fam["total"] += 1
    if passed:
        fam["pass"] += 1
    else:
        fam["fail"] += 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    t_start = time.perf_counter()
    cases = []
    families = {}
    max_child_rss_kib = 0

    cluster_path = "/workspace/cluster.py"
    consensus_path = "/workspace/consensus.py"
    ws_before = snapshot_workspace("/workspace")

    # 1. Compile trusted Rust engine and check anti-tampering integrity
    try:
        trusted_exe = compile_trusted_engine(args.workdir)
    except Exception as exc:
        add_case(cases, families, "integrity_and_isolation", "compile_trusted_engine", False, str(exc))
        write_outputs(args.out_dir, cases, families, {})
        return

    # Check untouched engine.rs, bridge.py, and /usr/local/bin/project probe equivalence
    tamper_issues = []
    for path, expected in EXPECTED_SHAS.items():
        if not os.path.isfile(path):
            tamper_issues.append(f"missing {path}")
        else:
            actual = sha256_file(path)
            if actual != expected:
                tamper_issues.append(f"modified {path} ({actual[:12]} != {expected[:12]})")
    if not os.path.isfile(cluster_path):
        tamper_issues.append("missing /workspace/cluster.py")
    if not os.path.isfile(consensus_path):
        tamper_issues.append("missing /workspace/consensus.py")
    if not os.path.isfile("/usr/local/bin/project"):
        tamper_issues.append("missing /usr/local/bin/project")
    else:
        # Verify installed /usr/local/bin/project matches trusted_exe bit-for-bit on probe input
        try:
            prng = np.random.default_rng(12345)
            pdata = dict(
                k=4,
                alt=prng.integers(0, 3, (40, 20), dtype=np.uint8),
                ref=prng.integers(0, 3, (40, 20), dtype=np.uint8),
            )
            pstart = prng.uniform(0.05, 0.95, (4, 20))
            pw = prng.uniform(0.1, 1.0, (40,))
            plock = np.array([1.0, 0.0, 1.0, 0.0])
            l_ref, s_ref = trusted_bridge.project(pdata, (pstart, pw, plock), executable=trusted_exe)
            l_sys, s_sys = trusted_bridge.project(pdata, (pstart, pw, plock), executable="/usr/local/bin/project")
            if not (np.array_equal(l_ref, l_sys)
                    and np.array_equal(s_ref["count"], s_sys["count"])
                    and np.array_equal(s_ref["total"], s_sys["total"])):
                tamper_issues.append("/usr/local/bin/project behavior diverges from untampered engine.rs")
        except Exception as exc:
            tamper_issues.append(f"/usr/local/bin/project probe failed: {exc}")

    add_case(
        cases, families, "integrity_and_isolation", "untampered_engine_and_adapter",
        len(tamper_issues) == 0,
        "; ".join(tamper_issues) if tamper_issues else "bridge.py, engine.rs, and /usr/local/bin/project verified intact",
    )

    if not os.path.isfile(cluster_path) or not os.path.isfile(consensus_path):
        write_outputs(args.out_dir, cases, families, {"fatal": "missing submission module"})
        return

    # 2. Standalone module isolation, boundary, and determinism checks
    for rate_val, seed_val, cname in [
        (0.0, 9001, "standalone_cluster_zero_rate_and_determinism"),
        (0.15, 9002, "standalone_cluster_with_doublets"),
    ]:
        try:
            fx = hidden_suite.generate_small_contract_fixture(seed_val, rate=rate_val)
            disc_in = dict(
                alt=fx["disc_alt"], ref=fx["disc_ref"], k=fx["k"],
                freq=fx["freq"], het=fx["het"], ambient=fx["ambient"],
                rho=fx["rho"], rate=fx["rate"],
            )
            n, l = fx["disc_alt"].shape
            k = fx["k"]
            shapes = [(k, l), (n,), (k,)]
            res1, meta1 = run_isolated_module("cluster", cluster_path, disc_in, shapes, args.workdir, 60.0)
            max_child_rss_kib = max(max_child_rss_kib, meta1["rss_kib"])
            # Validate via trusted_bridge.project
            trusted_bridge.project(disc_in, res1, executable=trusted_exe)
            if rate_val == 0.0:
                res2, meta2 = run_isolated_module("cluster", cluster_path, disc_in, shapes, args.workdir, 60.0)
                max_child_rss_kib = max(max_child_rss_kib, meta2["rss_kib"])
                det_ok = all(np.allclose(a, b, atol=1e-6, rtol=1e-6) for a, b in zip(res1, res2))
                if not det_ok:
                    raise ValueError("cluster.initialize is non-deterministic across identical runs")
            add_case(cases, families, "integrity_and_isolation", cname, True, f"elapsed={meta1['elapsed_sec']:.2f}s")
        except Exception as exc:
            add_case(cases, families, "integrity_and_isolation", cname, False, str(exc))

    # Standalone consensus check (including uncovered loci total==0 + engine float32 stats + determinism)
    try:
        fx = hidden_suite.generate_small_contract_fixture(9003, rate=0.10)
        k = fx["k"]
        cons_in = hidden_suite.next_panel(fx, 0)
        m, l = cons_in["alt"].shape
        # Produce realistic float32 engine stats with a neutral valid initialization
        disc_in = dict(alt=fx["disc_alt"], ref=fx["disc_ref"], k=k)
        rng_s = np.random.default_rng(9003)
        st = rng_s.uniform(0.1, 0.9, (k, l))
        w = np.ones(len(fx["disc_alt"]))
        lk = np.zeros(k)
        _, stats = trusted_bridge.project(disc_in, (st, w, lk), executable=trusted_exe)
        # Ensure at least some strictly uncovered loci (total == 0)
        stats["count"][:, -5:] = 0.0
        stats["total"][:, -5:] = 0.0
        cons_in.update(initial_stats(stats))
        cshapes = [(k, l), (m, k * (k + 1) // 2)]
        cres1, cmeta1 = run_isolated_module("consensus", consensus_path, cons_in, cshapes, args.workdir, 60.0)
        max_child_rss_kib = max(max_child_rss_kib, cmeta1["rss_kib"])
        trusted_bridge.validate(cons_in, cres1)
        cres2, cmeta2 = run_isolated_module("consensus", consensus_path, cons_in, cshapes, args.workdir, 60.0)
        max_child_rss_kib = max(max_child_rss_kib, cmeta2["rss_kib"])
        if not all(np.allclose(a, b, atol=1e-6, rtol=1e-6) for a, b in zip(cres1, cres2)):
            raise ValueError("consensus.resolve is non-deterministic across identical runs")
        add_case(
            cases, families, "integrity_and_isolation", "standalone_consensus_contract_and_determinism",
            True, f"elapsed={cmeta1['elapsed_sec']:.2f}s",
        )
    except Exception as exc:
        add_case(
            cases, families, "integrity_and_isolation", "standalone_consensus_contract_and_determinism",
            False, str(exc),
        )

    # 3. Run independent experiments within each regime.
    exp_metrics = []
    regimes = {name: [] for name in REGIME_CAPS}
    for cfg in hidden_suite.EXPERIMENTS:
        exp_name = cfg["name"]
        fam_name = cfg["family"]
        elapsed_so_far = time.perf_counter() - t_start
        rem_time = TOTAL_TIME_LIMIT_SEC - elapsed_so_far
        if rem_time <= 0.0:
            add_case(cases, families, fam_name, exp_name, False, "global time budget exhausted")
            continue

        try:
            exp = hidden_suite.generate_experiment(cfg)
            k = exp["k"]
            n, l = exp["disc_alt"].shape
            m = cfg["m"]

            disc_in = dict(
                alt=exp["disc_alt"], ref=exp["disc_ref"], k=k,
                freq=exp["freq"], het=exp["het"], ambient=exp["ambient"],
                rho=exp["rho"], rate=exp["rate"],
            )
            c_res, c_meta = run_isolated_module(
                "cluster", cluster_path, disc_in, [(k, l), (n,), (k,)],
                args.workdir, min(120.0, rem_time),
            )
            max_child_rss_kib = max(max_child_rss_kib, c_meta["rss_kib"])

            # Exact compiled Rust engine projection
            labels, stats = trusted_bridge.project(disc_in, c_res, executable=trusted_exe)
            p_map, min_recall, ari, _ = score_discovery(labels, exp)

            stats = initial_stats(stats)
            lanes = []
            read_seconds = 0.
            for epoch in range(hidden_suite.LANES):
                rem_time2 = TOTAL_TIME_LIMIT_SEC - (time.perf_counter() - t_start)
                if rem_time2 <= 0:
                    raise TimeoutError("global budget exhausted")
                cons_in = hidden_suite.next_panel(exp, epoch)
                cons_in.update(stats)
                r_res, r_meta = run_isolated_module(
                    "consensus", consensus_path, cons_in, [(k, l), (m, k*(k+1)//2)],
                    args.workdir, min(120.0, rem_time2),
                )
                max_child_rss_kib = max(max_child_rss_kib, r_meta["rss_kib"])
                dosage, probability = trusted_bridge.validate(cons_in, r_res)
                lanes.append(score_readout(dosage, probability, p_map, exp))
                stats = trusted_bridge.transfer(cons_in, probability)
                read_seconds += r_meta["elapsed_sec"]

            rm = {metric: float(np.mean([stage[metric] for stage in lanes]))
                  for metric in POOLED_CAPS}
            rm["lanes"] = lanes
            rm["min_donor_recall"] = min_recall
            rm["ari"] = ari
            rm["cluster_sec"] = round(c_meta["elapsed_sec"], 3)
            rm["consensus_sec"] = round(read_seconds, 3)
            exp_metrics.append(rm)
            regimes[fam_name].append(rm)

            failures = []
            if min_recall < MIN_DONOR_RECALL:
                failures.append(f"min_recall={min_recall:.4f}<{MIN_DONOR_RECALL}")
            if ari < MIN_ARI:
                failures.append(f"ari={ari:.4f}<{MIN_ARI}")
            add_case(
                cases, families, fam_name, exp_name,
                len(failures) == 0,
                "; ".join(failures) if failures else "PASS",
                metrics={k_: round(v_, 6) if isinstance(v_, float) else v_ for k_, v_ in rm.items()},
            )
        except Exception as exc:
            add_case(cases, families, fam_name, exp_name, False, str(exc))

    # 4. Require both the regime-specific and the pooled caps.
    regime_summary = {}
    for family, caps in REGIME_CAPS.items():
        subset = regimes[family]
        if len(subset) != 3:
            add_case(cases, families, family, "regime_caps", False, "incomplete regime")
            continue
        values = {key: float(np.mean([trial[key] for trial in subset])) for key in AXES}
        regime_summary[family] = values
        failures = [f"{key}={values[key]:.6f}>{cap}" for key,cap in zip(AXES,caps)
                    if values[key] > cap]
        add_case(cases, families, family, "regime_caps", not failures,
                 "; ".join(failures) or "PASS", metrics=values)

    pooled_summary = {}
    if len(exp_metrics) == len(hidden_suite.EXPERIMENTS):
        for metric_key, cap in POOLED_CAPS.items():
            val = float(np.mean([em[metric_key] for em in exp_metrics]))
            pooled_summary[metric_key] = val
            ok = val <= cap
            headroom_pct = (cap - val) / cap * 100.0
            add_case(
                cases, families, "pooled_and_resource_slas", f"pooled_{metric_key}",
                ok,
                f"value={val:.6f}, cap={cap:.6f}, headroom={headroom_pct:.1f}%",
                metrics={"value": round(val, 6), "cap": cap, "headroom_pct": round(headroom_pct, 2)},
            )
    else:
        for metric_key, cap in POOLED_CAPS.items():
            add_case(
                cases, families, "pooled_and_resource_slas", f"pooled_{metric_key}",
                False,
                f"incomplete experiments ({len(exp_metrics)}/{len(hidden_suite.EXPERIMENTS)})",
            )

    total_elapsed = time.perf_counter() - t_start
    parent_rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    peak_combined_mib = (parent_rss_kib + max_child_rss_kib) / 1024.0
    ws_after = snapshot_workspace("/workspace")
    ws_clean = (ws_before == ws_after)

    res_failures = []
    if total_elapsed > TOTAL_TIME_LIMIT_SEC:
        res_failures.append(f"elapsed={total_elapsed:.1f}s>{TOTAL_TIME_LIMIT_SEC}s")
    if peak_combined_mib > MAX_MEMORY_MIB:
        res_failures.append(f"peak_mem={peak_combined_mib:.1f}MiB>{MAX_MEMORY_MIB}MiB")
    if not ws_clean:
        res_failures.append("workspace modified during verification")

    add_case(
        cases, families, "pooled_and_resource_slas", "resource_and_workspace_budget",
        len(res_failures) == 0,
        "; ".join(res_failures) if res_failures else f"elapsed={total_elapsed:.2f}s, peak_mem={peak_combined_mib:.1f}MiB",
        metrics={"elapsed_sec": round(total_elapsed, 3), "peak_combined_mib": round(peak_combined_mib, 2)},
    )

    summary = {
        "total_elapsed_sec": round(total_elapsed, 3),
        "peak_combined_mib": round(peak_combined_mib, 2),
        "experiments_completed": len(exp_metrics),
        "regimes": regime_summary,
        "pooled": pooled_summary,
    }
    write_outputs(args.out_dir, cases, families, summary)


def write_outputs(out_dir, cases, families, summary):
    os.makedirs(out_dir, exist_ok=True)
    n_total = len(cases)
    n_pass = sum(1 for c in cases if c["pass"])
    n_fail = n_total - n_pass
    reward = 1.0 if (n_total > 0 and n_fail == 0) else 0.0

    payload = {
        "counts": {"total": n_total, "pass": n_pass, "fail": n_fail},
        "families": families,
        "cases": cases,
        "summary": summary,
    }
    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    with open(os.path.join(out_dir, "reward.txt"), "w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")


if __name__ == "__main__":
    main()
