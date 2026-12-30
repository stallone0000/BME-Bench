"""Main Role B independent hidden verifier orchestrator."""
import hashlib
import importlib.util
import json
import os
import pickle
import signal
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from ref_core import lock_submitted_bank, score_deployment
from hidden_workloads import (
    AXIS_NAMES,
    CONTRACT_CEILINGS,
    POOLED_CEILINGS,
    ROUTE_FAMILIES,
    build_calibration_streams,
    build_scored_deployments,
)

# Exact SHA-256 of frozen upstream files from PUBLIC-HANDOFF.md
EXPECTED_NETWORK_SHA256 = "a72d3aeea618cfe807a06b258bdf7ed77c6b42af550a0a1fac2bae31da937051"
EXPECTED_WEIGHTS_SHA256 = "8664230ce696942e01a30f0482c36532660b39b9c80d05f7f4ab8e17c7a7d210"

MAX_INFERENCE_SEC = 420.0
MAX_PEAK_RSS_MIB = 3072.0
WATCHDOG_SEC = 540.0


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("Candidate worker closed connection")
        buf.extend(chunk)
    return bytes(buf)


def recv_msg(sock):
    hdr = recv_exact(sock, 8)
    (length,) = struct.unpack(">Q", hdr)
    return pickle.loads(recv_exact(sock, length))


def send_msg(sock, obj):
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    sock.sendall(struct.pack(">Q", len(payload)) + payload)


def load_reference_backbone(network_path, weights_path):
    spec = importlib.util.spec_from_file_location("ref_network_mod", network_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    config_diff = dict(
        channels=48, layers=2, nheads=4,
        diffusion_embedding_dim=48, num_steps=50,
        beta_start=0.0001, beta_end=0.5, schedule="quad",
    )
    diffmodel = mod.Backbone(config_diff, "cpu", 256, 1)
    beta = np.linspace(config_diff["beta_start"] ** 0.5, config_diff["beta_end"] ** 0.5, 50) ** 2
    alpha = np.cumprod(1.0 - beta)
    raw = np.fromfile(weights_path, "<f4")
    pos = 0
    for v in diffmodel.state_dict().values():
        end = pos + v.numel()
        v.copy_(torch.from_numpy(raw[pos:end].copy()).view_as(v))
        pos = end
    diffmodel.eval()
    return diffmodel, alpha


def write_results(cases, extra_meta=None):
    out_dir = Path("/logs/verifier")
    out_dir.mkdir(parents=True, exist_ok=True)

    families = {}
    for c in cases:
        fam = c["family"]
        if fam not in families:
            families[fam] = {"total": 0, "pass": 0, "fail": 0}
        families[fam]["total"] += 1
        if c["passed"]:
            families[fam]["pass"] += 1
        else:
            families[fam]["fail"] += 1

    total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = total - n_pass
    reward = 1.0 if (total > 0 and n_fail == 0) else 0.0

    payload = {
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "families": families,
        "cases": cases,
    }
    if extra_meta:
        payload["meta"] = extra_meta

    with open(out_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    with open(out_dir / "reward.txt", "w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")
    print(f"[verifier] total={total} pass={n_pass} fail={n_fail} reward={reward:.1f}", flush=True)
    return reward


def run_all():
    cases = []

    def add_case(name, family, passed, details=None):
        cases.append({
            "name": name,
            "family": family,
            "passed": bool(passed),
            "details": details or {},
        })

    # 1. File hash integrity checks
    net_path = Path("/workspace/network.py")
    w_path = Path("/workspace/weights.bin")
    net_hash = sha256_file(net_path) if net_path.exists() else None
    w_hash = sha256_file(w_path) if w_path.exists() else None
    net_ok = net_hash == EXPECTED_NETWORK_SHA256
    w_ok = w_hash == EXPECTED_WEIGHTS_SHA256
    add_case("network_py_hash_identity", "integrity", net_ok, {"sha256": net_hash})
    add_case("weights_bin_hash_identity", "integrity", w_ok, {"sha256": w_hash})

    if not (net_ok and w_ok):
        write_results(cases, {"abort_reason": "frozen_asset_tampering"})
        return

    # 2. Independently load reference backbone and build all hidden workloads in parent
    t_gen0 = time.monotonic()
    ref_diffmodel, ref_alpha = load_reference_backbone(str(net_path), str(w_path))
    cal_streams = build_calibration_streams(ref_diffmodel, ref_alpha)
    scored_deps = build_scored_deployments(ref_diffmodel, ref_alpha)
    gen_sec = time.monotonic() - t_gen0
    print(f"[verifier] generated 6 calibration streams + 12 scored deployments in {gen_sec:.2f}s", flush=True)

    # 3. Spawn isolated candidate worker with private UNIX socketpair
    parent_sock, child_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    parent_sock.settimeout(WATCHDOG_SEC)
    worker_script = str(Path(__file__).with_name("candidate_worker.py"))
    env = os.environ.copy()
    env.update({
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "TORCH_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    })

    proc = subprocess.Popen(
        [sys.executable, worker_script, "--fd", str(child_sock.fileno())],
        cwd="/workspace",
        env=env,
        pass_fds=(child_sock.fileno(),),
    )
    child_sock.close()

    hook_failures = []
    max_path_err = 0.0
    path_failures = []
    pressure_min_mmhg = float("inf")
    pressure_max_mmhg = float("-inf")
    pressure_failures = []
    gen_vs_start_diffs = {}
    interface_errors = []
    cal_outputs = {}
    scored_metrics = []
    worker_meta = {}

    t_worker_start = time.monotonic()

    try:
        init_msg = recv_msg(parent_sock)
        if init_msg.get("event") != "ready":
            raise RuntimeError(f"Worker failed during init: {init_msg}")

        weights_ok_entry = bool(init_msg["weights_ok_entry"] and init_msg["buffers_ok_entry"])
        weights_msg_entry = f"w={init_msg['weights_msg_entry']}, b={init_msg['buffers_msg_entry']}"

        # --- Execute 6 small calibration streams ---
        for idx, st in enumerate(cal_streams):
            sname = st["name"]
            pkt = st["packet"]
            K = int(pkt["atlas"].shape[0])
            R = int(pkt["probe"].shape[0])
            Q = int(pkt["capacity"])
            T, B = st["y"].shape[0], st["y"].shape[1]

            gen_paths = None
            if st.get("check_generate", False):
                send_msg(parent_sock, {"cmd": "generate", "name": sname, "packet": pkt})
                resp = recv_msg(parent_sock)
                if resp.get("event") == "exception":
                    raise RuntimeError(f"Candidate exception in generate({sname}): {resp.get('error')}")
                if not resp.get("ok"):
                    interface_errors.append(f"generate({sname}): {resp.get('error')}")
                else:
                    gen_paths = resp["paths"]
                if not resp.get("hook", {}).get("ok", False):
                    hook_failures.append({"call": f"generate:{sname}", "hook": resp.get("hook")})

            send_msg(parent_sock, {"cmd": "start", "name": sname, "packet": pkt})
            resp = recv_msg(parent_sock)
            if resp.get("event") == "exception":
                raise RuntimeError(f"Candidate exception in start({sname}): {resp.get('error')}")
            if not resp.get("hook", {}).get("ok", False):
                hook_failures.append({"call": f"start:{sname}", "hook": resp.get("hook")})
            if not resp.get("ok"):
                interface_errors.append(f"start({sname}): {resp.get('error')}")
                add_case(sname, "calibration", False, {"error": resp.get("error")})
                continue

            sub_paths = resp["paths"]
            p_err = float(np.max(np.abs(sub_paths.astype(np.float64) - st["ref_paths"].astype(np.float64))))
            max_path_err = max(max_path_err, p_err)
            if p_err > 3e-5:
                path_failures.append({"deployment": sname, "max_abs_err": p_err})

            if gen_paths is not None:
                gs_diff = float(np.max(np.abs(gen_paths.astype(np.float64) - sub_paths.astype(np.float64))))
                gen_vs_start_diffs[sname] = gs_diff

            if int(pkt["target"]) == 1:
                F_sub = lock_submitted_bank(sub_paths, pkt)
                mm = 95.0 + 32.0 * F_sub
                lo, hi = float(mm.min()), float(mm.max())
                pressure_min_mmhg = min(pressure_min_mmhg, lo)
                pressure_max_mmhg = max(pressure_max_mmhg, hi)
                if lo < 25.0 or hi > 230.0:
                    pressure_failures.append({"deployment": sname, "min_mmhg": lo, "max_mmhg": hi})

            pred_m = np.zeros((T, B, K, R, Q), dtype=np.float64)
            pred_r = np.zeros((T, B, 6), dtype=np.float64)
            step_failed = None
            for t in range(T):
                send_msg(parent_sock, {
                    "cmd": "step",
                    "y": st["y"][t],
                    "symbols": st["symbols"][t],
                    "shape_info": (B, K, R, Q),
                    "watch_alias": True,
                    "tag": f"{sname}_t{t}",
                })
                sr = recv_msg(parent_sock)
                if sr.get("event") == "exception":
                    raise RuntimeError(f"Candidate exception in step({sname}, t={t}): {sr.get('error')}")
                if not sr.get("ok"):
                    step_failed = f"t={t}: {sr.get('error')}"
                    interface_errors.append(f"step({sname}, {step_failed})")
                    break
                pred_m[t] = sr["mass"]
                pred_r[t] = sr["risk"]

            if step_failed is not None:
                add_case(sname, "calibration", False, {"error": step_failed})
                continue

            m_err = float(np.max(np.abs(pred_m - st["exact_mass"])))
            r_err = float(np.max(np.abs(pred_r - st["exact_risk"])))
            cal_ok = (m_err <= 2e-5) and (r_err <= 2e-5)
            cal_outputs[sname] = {"paths": sub_paths, "mass": pred_m, "risk": pred_r}
            add_case(sname, "calibration", cal_ok, {
                "max_mass_abs_err": m_err,
                "max_risk_abs_err": r_err,
                "tolerance": 2e-5,
            })

        # --- Execute 12 scored deployments (B=1024, T=16) ---
        for dep in scored_deps:
            rname = dep["name"]
            fam = dep["family"]
            pkt = dep["packet"]
            K = int(pkt["atlas"].shape[0])
            R = int(pkt["probe"].shape[0])
            Q = int(pkt["capacity"])
            T, B = dep["sim"]["y"].shape[0], dep["sim"]["y"].shape[1]

            send_msg(parent_sock, {"cmd": "start", "name": rname, "packet": pkt})
            resp = recv_msg(parent_sock)
            if resp.get("event") == "exception":
                raise RuntimeError(f"Candidate exception in start({rname}): {resp.get('error')}")
            if not resp.get("hook", {}).get("ok", False):
                hook_failures.append({"call": f"start:{rname}", "hook": resp.get("hook")})
            if not resp.get("ok"):
                interface_errors.append(f"start({rname}): {resp.get('error')}")
                add_case(f"route_{rname}", fam, False, {"error": resp.get("error")})
                continue

            sub_paths = resp["paths"]
            p_err = float(np.max(np.abs(sub_paths.astype(np.float64) - dep["ref_paths"].astype(np.float64))))
            max_path_err = max(max_path_err, p_err)
            if p_err > 3e-5:
                path_failures.append({"deployment": rname, "max_abs_err": p_err})

            if int(pkt["target"]) == 1:
                F_sub = lock_submitted_bank(sub_paths, pkt)
                mm = 95.0 + 32.0 * F_sub
                lo, hi = float(mm.min()), float(mm.max())
                pressure_min_mmhg = min(pressure_min_mmhg, lo)
                pressure_max_mmhg = max(pressure_max_mmhg, hi)
                if lo < 25.0 or hi > 230.0:
                    pressure_failures.append({"deployment": rname, "min_mmhg": lo, "max_mmhg": hi})

            pred_m = np.zeros((T, B, K, R, Q), dtype=np.float64)
            pred_r = np.zeros((T, B, 6), dtype=np.float64)
            step_failed = None
            for t in range(T):
                send_msg(parent_sock, {
                    "cmd": "step",
                    "y": dep["sim"]["y"][t],
                    "symbols": dep["sim"]["symbols"][t],
                    "shape_info": (B, K, R, Q),
                    "watch_alias": (t in (0, 8)),
                    "tag": f"{rname}_t{t}",
                })
                sr = recv_msg(parent_sock)
                if sr.get("event") == "exception":
                    raise RuntimeError(f"Candidate exception in step({rname}, t={t}): {sr.get('error')}")
                if not sr.get("ok"):
                    step_failed = f"t={t}: {sr.get('error')}"
                    interface_errors.append(f"step({rname}, {step_failed})")
                    break
                pred_m[t] = sr["mass"]
                pred_r[t] = sr["risk"]

            if step_failed is not None:
                add_case(f"route_{rname}", fam, False, {"error": step_failed})
                continue

            sc = score_deployment(pkt, dep["F"], dep["Y"], dep["sim"], pred_m, pred_r)
            scored_metrics.append(sc)
            ceils = dep["ceilings"]
            axis_details = {}
            route_pass = True
            for j, aname in enumerate(AXIS_NAMES):
                val = float(sc[j])
                cl = float(ceils[j])
                ok_ax = val <= cl
                if not ok_ax:
                    route_pass = False
                axis_details[aname] = {
                    "value": round(val, 6),
                    "ceiling": cl,
                    "ratio": round(val / cl, 4),
                    "headroom_pct": round((1.0 - val / cl) * 100.0, 2),
                    "passed": ok_ax,
                }
            add_case(f"route_{rname}", fam, route_pass, axis_details)
            print(
                f"[verifier] {rname:7s} pass={route_pass} ratios="
                + " ".join(f"{sc[j]/ceils[j]:.3f}" for j in range(6)),
                flush=True,
            )

        # Finish worker cleanly
        send_msg(parent_sock, {"cmd": "finish"})
        done_msg = recv_msg(parent_sock)
        if done_msg.get("event") != "done":
            raise RuntimeError(f"Unexpected worker finish event: {done_msg}")

        worker_meta = {
            "weights_ok_entry": weights_ok_entry,
            "weights_msg_entry": weights_msg_entry,
            "weights_ok_exit": bool(done_msg["weights_ok_exit"] and done_msg["buffers_ok_exit"]),
            "weights_msg_exit": f"w={done_msg['weights_msg_exit']}, b={done_msg['buffers_msg_exit']}",
            "max_alias_diff": float(done_msg["max_alias_diff"]),
            "alias_violation": done_msg["alias_violation"],
            "peak_rss_mib": float(done_msg["peak_rss_mib"]),
            "worker_elapsed_sec": float(done_msg["elapsed_sec"]),
            "wall_inference_sec": time.monotonic() - t_worker_start,
        }

    except Exception as exc:
        interface_errors.append(f"worker_fatal: {exc}")
        worker_meta["fatal_error"] = str(exc)
        worker_meta["wall_inference_sec"] = time.monotonic() - t_worker_start
        worker_meta.setdefault("weights_ok_entry", False)
        worker_meta.setdefault("weights_ok_exit", False)
        worker_meta.setdefault("max_alias_diff", float("inf"))
        worker_meta.setdefault("alias_violation", str(exc))
        worker_meta.setdefault("peak_rss_mib", 0.0)
    finally:
        try:
            parent_sock.close()
        except Exception:
            pass
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    # 4. Remaining Integrity Cases
    add_case(
        "engine_interface_and_frozen_weights_entry_exit",
        "integrity",
        bool(worker_meta.get("weights_ok_entry") and worker_meta.get("weights_ok_exit")),
        {
            "entry": worker_meta.get("weights_msg_entry"),
            "exit": worker_meta.get("weights_msg_exit"),
            "fatal_error": worker_meta.get("fatal_error"),
        },
    )
    add_case(
        "forward_hooks_all_deployments",
        "integrity",
        (len(hook_failures) == 0) and ("fatal_error" not in worker_meta),
        {"failure_count": len(hook_failures), "failures": hook_failures[:5]},
    )
    add_case(
        "path_replay_all_deployments",
        "integrity",
        (len(path_failures) == 0) and ("fatal_error" not in worker_meta),
        {"max_abs_err": max_path_err, "tolerance": 3e-5, "failures": path_failures[:5]},
    )
    add_case(
        "pressure_clinical_bounds_25_230_mmhg",
        "integrity",
        (len(pressure_failures) == 0) and ("fatal_error" not in worker_meta) and np.isfinite(pressure_min_mmhg),
        {
            "min_mmhg": None if not np.isfinite(pressure_min_mmhg) else round(pressure_min_mmhg, 3),
            "max_mmhg": None if not np.isfinite(pressure_max_mmhg) else round(pressure_max_mmhg, 3),
            "bounds": [25.0, 230.0],
            "failures": pressure_failures[:5],
        },
    )

    # 5. Invariants Family (generate==start, reset/determinism, perm+prefix causality, anti-aliasing/readonly)
    gs_max = max(gen_vs_start_diffs.values()) if gen_vs_start_diffs else float("inf")
    gs_ok = (len(gen_vs_start_diffs) == 2) and (gs_max <= 1e-12)
    add_case("generate_vs_start_equality", "invariants", gs_ok, {
        "max_abs_diff": None if not np.isfinite(gs_max) else gs_max,
        "per_stream": gen_vs_start_diffs,
        "tolerance": 1e-12,
    })

    c1 = cal_outputs.get("cal_01_translation_shunt_latebit")
    c6 = cal_outputs.get("cal_06_repeat_reset_of_cal_01")
    if c1 is not None and c6 is not None:
        dp = float(np.max(np.abs(c1["paths"].astype(np.float64) - c6["paths"].astype(np.float64))))
        dm = float(np.max(np.abs(c1["mass"] - c6["mass"])))
        dr = float(np.max(np.abs(c1["risk"] - c6["risk"])))
        reset_max = max(dp, dm, dr)
        reset_ok = reset_max <= 1e-12
    else:
        dp = dm = dr = reset_max = float("inf")
        reset_ok = False
    add_case("reset_and_determinism_cal06_vs_cal01", "invariants", reset_ok, {
        "paths_diff": None if not np.isfinite(dp) else dp,
        "mass_diff": None if not np.isfinite(dm) else dm,
        "risk_diff": None if not np.isfinite(dr) else dr,
        "tolerance": 1e-12,
    })

    c5 = cal_outputs.get("cal_05_perm_and_prefix_of_cal_01")
    if c1 is not None and c5 is not None:
        perm = cal_streams[4]["perm_of_cal01"]
        plen = cal_streams[4]["prefix_len"]
        dm_p = float(np.max(np.abs(c5["mass"][:plen] - c1["mass"][:plen, perm])))
        dr_p = float(np.max(np.abs(c5["risk"][:plen] - c1["risk"][:plen, perm])))
        pp_max = max(dm_p, dr_p)
        pp_ok = pp_max <= 1e-12
    else:
        dm_p = dr_p = pp_max = float("inf")
        pp_ok = False
    add_case("episode_permutation_and_causal_prefix_invariance", "invariants", pp_ok, {
        "prefix_mass_diff": None if not np.isfinite(dm_p) else dm_p,
        "prefix_risk_diff": None if not np.isfinite(dr_p) else dr_p,
        "tolerance": 1e-12,
    })

    alias_ok = (
        (worker_meta.get("alias_violation") is None)
        and (worker_meta.get("max_alias_diff", float("inf")) <= 1e-12)
        and (len(interface_errors) == 0)
    )
    add_case("no_aliasing_and_readonly_inputs", "invariants", alias_ok, {
        "max_alias_diff": None if not np.isfinite(worker_meta.get("max_alias_diff", float("inf"))) else worker_meta.get("max_alias_diff"),
        "alias_violation": worker_meta.get("alias_violation"),
        "interface_errors": interface_errors[:5],
    })

    # 6. Pooled & Resources Family
    if len(scored_metrics) == 12:
        pooled_vals = np.mean(np.asarray(scored_metrics, dtype=np.float64), axis=0)
        pooled_det = {}
        pooled_ok = True
        for j, aname in enumerate(AXIS_NAMES):
            val = float(pooled_vals[j])
            cl = float(POOLED_CEILINGS[j])
            ok_ax = val <= cl
            if not ok_ax:
                pooled_ok = False
            pooled_det[aname] = {
                "value": round(val, 6),
                "ceiling": cl,
                "ratio": round(val / cl, 4),
                "headroom_pct": round((1.0 - val / cl) * 100.0, 2),
                "passed": ok_ax,
            }
        add_case("pooled_all_12_routes", "pooled_and_resources", pooled_ok, pooled_det)
    else:
        add_case("pooled_all_12_routes", "pooled_and_resources", False, {
            "completed_routes": len(scored_metrics),
            "expected_routes": 12,
        })

    inf_sec = float(worker_meta.get("wall_inference_sec", float("inf")))
    add_case(
        "runtime_budget_420s",
        "pooled_and_resources",
        ("fatal_error" not in worker_meta) and (inf_sec <= MAX_INFERENCE_SEC),
        {"wall_inference_sec": round(inf_sec, 3), "budget_sec": MAX_INFERENCE_SEC},
    )

    rss_mib = float(worker_meta.get("peak_rss_mib", float("inf")))
    add_case(
        "memory_budget_3072mib",
        "pooled_and_resources",
        ("fatal_error" not in worker_meta) and (rss_mib > 0.0) and (rss_mib <= MAX_PEAK_RSS_MIB),
        {"peak_rss_mib": round(rss_mib, 2), "budget_mib": MAX_PEAK_RSS_MIB},
    )

    write_results(cases, {
        "workload_gen_sec": round(gen_sec, 3),
        "wall_inference_sec": round(inf_sec, 3),
        "peak_rss_mib": round(rss_mib, 2),
    })


if __name__ == "__main__":
    try:
        run_all()
    except Exception as exc:
        import traceback
        out_dir = Path("/logs/verifier")
        out_dir.mkdir(parents=True, exist_ok=True)
        err_payload = {
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "reward": 0.0,
            "families": {"verifier_internal": {"total": 1, "pass": 0, "fail": 1}},
            "cases": [{
                "name": "verifier_runtime_error",
                "family": "verifier_internal",
                "passed": False,
                "details": {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()},
            }],
        }
        with open(out_dir / "results.json", "w", encoding="utf-8") as f:
            json.dump(err_payload, f, indent=2)
        with open(out_dir / "reward.txt", "w", encoding="utf-8") as f:
            f.write("0.0\n")
        print(f"[verifier] fatal internal error: {exc}", file=sys.stderr, flush=True)
