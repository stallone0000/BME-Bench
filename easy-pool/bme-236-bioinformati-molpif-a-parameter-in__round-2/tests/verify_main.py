import hashlib
import json
import os
import pickle
import socket
import struct
import subprocess
import sys
import time
import numpy as np

from workloads import (
    CEILINGS,
    REGIMES,
    load_dp_lib,
    solve_exact_calibrated,
    score_drifted_case,
    generate_reference_checks,
    generate_drifted_case,
)

# Exact SHA-256 digests from the original environment files
EXPECTED_BRIDGE_SHA256 = "e42783b137689392f36db634a9160de6de0ab6d51f336191e764b67ac72ff78e"
EXPECTED_COMMON_SHA256 = "f8ef903e5082a175c693d7f839ed69dce962965facd2574e0e9d77745c8a072c"
EXPECTED_MODEL_PREFIX_LEN = 1548
EXPECTED_MODEL_PREFIX_SHA256 = "4b751b1fde9ae3b613c581860b18e6cdd95497dd25ef47b54610718062a17424"

MAX_SER_BYTES = 1_048_576
MAX_RSS_MIB = 3072.0
MAIN_TIMEOUT_SEC = 500.0
REPLAY_TIMEOUT_SEC = 60.0
DISPATCH_TIMEOUT_SEC = 45.0
N_DRIFTED_PER_REGIME = 1280


def _recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("worker closed connection")
        buf.extend(chunk)
    return bytes(buf)


def recv_msg(sock, timeout=None):
    sock.settimeout(timeout)
    hdr = _recv_exact(sock, 8)
    (length,) = struct.unpack("!Q", hdr)
    if length == 0:
        return None
    payload = _recv_exact(sock, length)
    return pickle.loads(payload)


def send_msg(sock, obj, timeout=None):
    sock.settimeout(timeout)
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    sock.sendall(struct.pack("!Q", len(payload)))
    sock.sendall(payload)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(65536)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def check_static_integrity():
    checks = []
    bridge_p = "/workspace/core/models/bridge.py"
    common_p = "/workspace/core/models/common.py"
    model_p = "/workspace/core/models/model.py"

    for name, path, expected in [
        ("bridge_digest", bridge_p, EXPECTED_BRIDGE_SHA256),
        ("common_digest", common_p, EXPECTED_COMMON_SHA256),
    ]:
        ok = os.path.isfile(path) and sha256_file(path) == expected
        checks.append({"id": name, "family": "integrity_and_contract", "pass": ok, "detail": "OK" if ok else f"digest mismatch for {path}"})

    if os.path.isfile(model_p):
        raw = open(model_p, "rb").read()
        ok_pref = len(raw) >= EXPECTED_MODEL_PREFIX_LEN and hashlib.sha256(raw[:EXPECTED_MODEL_PREFIX_LEN]).hexdigest() == EXPECTED_MODEL_PREFIX_SHA256
    else:
        ok_pref = False
    checks.append({
        "id": "model_prefix_digest",
        "family": "integrity_and_contract",
        "pass": ok_pref,
        "detail": "OK" if ok_pref else "model.py byte prefix through '    def interdependency_modeling(' modified",
    })
    return checks


def run_dispatch_probe(worker_script):
    parent_sock, child_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    t0 = time.monotonic()
    proc = subprocess.Popen(
        [sys.executable, "-I", worker_script, "dispatch", str(child_sock.fileno())],
        pass_fds=(child_sock.fileno(),),
        cwd="/workspace",
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    child_sock.close()
    res = None
    err = None
    try:
        res = recv_msg(parent_sock, timeout=DISPATCH_TIMEOUT_SEC)
    except Exception as e:
        err = str(e)
    finally:
        parent_sock.close()
    try:
        proc.wait(timeout=max(1.0, DISPATCH_TIMEOUT_SEC - (time.monotonic() - t0)))
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        err = err or f"dispatch probe timed out after {DISPATCH_TIMEOUT_SEC}s"
    elapsed = time.monotonic() - t0
    if res is None:
        return {"ok": False, "errors": [err or "no response"], "elapsed_sec": elapsed, "peak_rss_mib": 0.0, "max_contact_discrepancy": None}
    res["elapsed_sec"] = elapsed
    if proc.returncode != 0:
        res["ok"] = False
        res.setdefault("errors", []).append(f"non-zero exit code {proc.returncode}")
    return res


def validate_case_outputs(case, deff, out, ser_bytes, ref_M=None, ref_B=None):
    """Validate shapes, dtypes, bounds, conservation, restraint support, serialization, and optional exact ref accuracy."""
    H = case["xyz"].shape[0]
    N = case["obs"].shape[0]
    G = case["graph"][:N, :N].astype(np.float64)
    restraint = case["restraint"]
    sd = case["sd"]

    if ser_bytes > MAX_SER_BYTES:
        return False, f"serialized size {ser_bytes} > {MAX_SER_BYTES}"

    mass = out["mass"]
    bonds = out["bonds"]
    poses = out["poses"]
    labels = out["labels"]

    if mass.shape != (H, N, N) or bonds.shape != (N, N):
        return False, f"shape mismatch: mass={mass.shape}, bonds={bonds.shape}, expected {(H, N, N)}, {(N, N)}"
    if mass.dtype != np.float64 or bonds.dtype != np.float64:
        return False, f"dtype mismatch: mass={mass.dtype}, bonds={bonds.dtype}, expected float64"
    if not (np.all(np.isfinite(mass)) and np.all(np.isfinite(bonds))):
        return False, "non-finite entry in mass or bonds"
    if float(np.min(mass)) < -1e-9 or float(np.max(mass)) > 1.0 + 1e-9:
        return False, f"mass out of [-1e-9, 1+1e-9]: [{np.min(mass):.3e}, {np.max(mass):.3e}]"
    if float(np.min(bonds)) < -1e-9 or float(np.max(bonds)) > 1.0 + 1e-9:
        return False, f"bonds out of [-1e-9, 1+1e-9]: [{np.min(bonds):.3e}, {np.max(bonds):.3e}]"

    # Conservation checks (tol = 2e-6 per scalar)
    tol = 2e-6
    w = mass[:, 0, :].sum(axis=1)
    if abs(float(w.sum()) - 1.0) > tol:
        return False, f"sum(w)={w.sum():.8f} != 1"
    row_err = float(np.max(np.abs(mass.sum(axis=2) - w[:, None])))
    col_err = float(np.max(np.abs(mass.sum(axis=1) - w[:, None])))
    if row_err > tol or col_err > tol:
        return False, f"mass marginal conservation error: row={row_err:.3e}, col={col_err:.3e}"
    sym_err = float(np.max(np.abs(bonds - bonds.T)))
    diag_err = float(np.max(np.abs(np.diag(bonds))))
    tot_err = abs(float(bonds.sum()) - float(G.sum()))
    deg_err = float(np.max(np.abs(bonds.sum(axis=1) - (mass.sum(axis=0) @ G.sum(axis=1)))))
    if sym_err > tol or diag_err > tol or tot_err > tol or deg_err > tol:
        return False, f"bond conservation error: sym={sym_err:.3e}, diag={diag_err:.3e}, tot={tot_err:.3e}, deg={deg_err:.3e}"

    # Particles
    if poses.shape != (8,) or labels.shape != (8, N):
        return False, f"particle shape mismatch: poses={poses.shape}, labels={labels.shape}"
    if not (np.issubdtype(poses.dtype, np.integer) and poses.dtype != np.bool_):
        return False, f"poses dtype {poses.dtype} is not integer"
    if not (np.issubdtype(labels.dtype, np.integer) and labels.dtype != np.bool_):
        return False, f"labels dtype {labels.dtype} is not integer"
    if int(np.min(poses)) < 0 or int(np.max(poses)) >= H:
        return False, f"poses out of [0, {H})"
    expected_perm = np.arange(N, dtype=np.int64)
    for s in range(8):
        p_s = labels[s]
        if not np.array_equal(np.sort(p_s), expected_perm):
            return False, f"particle {s} is not a permutation of 0..{N-1}"
        h_s = int(poses[s])
        d_links = deff[h_s, p_s[:-1], p_s[1:]]
        res = np.abs(restraint - d_links) / sd
        max_r = float(np.max(res))
        if max_r > 2.5:
            return False, f"particle {s} violates distance support bound: max |r|={max_r:.6f} > 2.5"

    if ref_M is not None and ref_B is not None:
        m_err = float(np.max(np.abs(mass - ref_M)))
        b_err = float(np.max(np.abs(bonds - ref_B)))
        if m_err > 2e-6 or b_err > 2e-6:
            return False, f"exact posterior error: mass={m_err:.3e}, bonds={b_err:.3e} (> 2e-6)"

    return True, "OK"


def canonical_multiset(poses, labels):
    return sorted((int(poses[s]), tuple(int(x) for x in labels[s])) for s in range(8))


def main():
    so_path = sys.argv[1]
    worker_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker.py")
    out_dir = "/logs/verifier"
    os.makedirs(out_dir, exist_ok=True)

    dp_lib = load_dp_lib(so_path)
    cases_log = []
    families_summary = {}

    def record_case(cid, family, passed, detail="", metrics=None):
        entry = {"id": cid, "family": family, "pass": bool(passed), "detail": detail}
        if metrics:
            entry["metrics"] = metrics
        cases_log.append(entry)
        fs = families_summary.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fs["total"] += 1
        if passed:
            fs["pass"] += 1
        else:
            fs["fail"] += 1

    # 1. Static integrity checks
    for chk in check_static_integrity():
        record_case(chk["id"], chk["family"], chk["pass"], chk["detail"])

    # 2. Dispatch & upstream GaussianSmearing probe
    disp = run_dispatch_probe(worker_script)
    disp_time_ok = disp["elapsed_sec"] <= DISPATCH_TIMEOUT_SEC
    disp_rss_ok = disp.get("peak_rss_mib", 0.0) <= MAX_RSS_MIB
    record_case(
        "dispatch_subclass_and_contacts",
        "dispatch_and_upstream_probe",
        bool(disp.get("ok", False)),
        "OK" if disp.get("ok", False) else "; ".join(disp.get("errors", ["failed"])),
        {"max_contact_discrepancy": disp.get("max_contact_discrepancy"), "elapsed_sec": round(disp["elapsed_sec"], 3)},
    )
    record_case(
        "dispatch_budget",
        "resource_and_runtime_budgets",
        disp_time_ok and disp_rss_ok,
        f"elapsed={disp['elapsed_sec']:.2f}s (<= {DISPATCH_TIMEOUT_SEC}s), rss={disp.get('peak_rss_mib', 0.0):.1f} MiB (<= {MAX_RSS_MIB} MiB)",
    )

    # 3. Generate 20 calibrated reference checks + 4 x 1,280 drifted scans (deterministic seeds)
    t_gen0 = time.monotonic()
    ref_checks = generate_reference_checks(seed=236001)
    # Build deterministic shuffled order of all 5,120 drifted scans across the 4 populations
    regime_seeds = {"Early": 236101, "Balanced": 236202, "Late": 236303, "Split": 236404}
    regime_rngs = {r: np.random.default_rng(s) for r, s in regime_seeds.items()}
    shuffle_rng = np.random.default_rng(236999)
    drifted_plan = []
    for r in REGIMES:
        for k in range(N_DRIFTED_PER_REGIME):
            drifted_plan.append((r, k))
    perm_idx = shuffle_rng.permutation(len(drifted_plan))
    drifted_plan = [drifted_plan[int(i)] for i in perm_idx]

    # Pre-select 24 scored drifted cases (6 per regime, spread across stream) for reverse replay
    replay_indices = set()
    reg_seen = {r: 0 for r in REGIMES}
    for stream_pos, (r, _) in enumerate(drifted_plan):
        if reg_seen[r] < 6 and (stream_pos % 17 == 0 or stream_pos > len(drifted_plan) - 64):
            replay_indices.add(stream_pos)
            reg_seen[r] += 1
    # Ensure exactly 24 replay cases
    for stream_pos, (r, _) in enumerate(drifted_plan):
        if len(replay_indices) >= 24:
            break
        if stream_pos not in replay_indices and reg_seen[r] < 6:
            replay_indices.add(stream_pos)
            reg_seen[r] += 1
    assert len(replay_indices) == 24

    # 4. Launch isolated main worker (python3 -I) over Unix socketpair
    parent_sock, child_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    t_main0 = time.monotonic()
    proc = subprocess.Popen(
        [sys.executable, "-I", worker_script, "stream", str(child_sock.fileno())],
        pass_fds=(child_sock.fileno(),),
        cwd="/workspace",
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    child_sock.close()

    main_fatal = None
    main_peak_rss = 0.0
    replay_records = []  # list of (stream_pos, case, deff, main_out)
    regime_errors = {r: {ax: [] for ax in "XYBRF"} for r in REGIMES}
    drifted_hard_pass = {r: 0 for r in REGIMES}
    drifted_hard_fail = {r: 0 for r in REGIMES}
    drifted_first_failures = []

    try:
        ready_msg = recv_msg(parent_sock, timeout=60.0)
        if not ready_msg or ready_msg.get("status") != "ready":
            raise RuntimeError(f"main worker failed startup: {ready_msg}")

        # 4a. Run 20 calibrated reference checks
        for sub_fam, cid, case, O, Q in ref_checks:
            rem = MAIN_TIMEOUT_SEC - (time.monotonic() - t_main0)
            if rem <= 0:
                raise TimeoutError(f"main worker exceeded {MAIN_TIMEOUT_SEC}s during reference checks")
            M_gt, B_gt, C_gt, J_gt, deff = solve_exact_calibrated(dp_lib, case, O, Q)
            send_msg(parent_sock, {"case": case}, timeout=rem)
            rem = MAIN_TIMEOUT_SEC - (time.monotonic() - t_main0)
            if rem <= 0:
                raise TimeoutError(f"main worker exceeded {MAIN_TIMEOUT_SEC}s")
            resp = recv_msg(parent_sock, timeout=rem)
            if resp.get("status") != "ok":
                record_case(cid, "calibrated_exact_posterior", False, resp.get("error", "worker error"))
                continue
            ok, detail = validate_case_outputs(case, deff, resp["out"], resp["ser_bytes"], ref_M=M_gt, ref_B=B_gt)
            m_err = float(np.max(np.abs(resp["out"]["mass"] - M_gt))) if resp["out"]["mass"].shape == M_gt.shape else None
            b_err = float(np.max(np.abs(resp["out"]["bonds"] - B_gt))) if resp["out"]["bonds"].shape == B_gt.shape else None
            record_case(cid, "calibrated_exact_posterior", ok, f"[{sub_fam}] {detail}", {"max_mass_err": m_err, "max_bonds_err": b_err})

        # 4b. Stream all 5,120 shuffled drifted scans
        for stream_pos, (reg, _) in enumerate(drifted_plan):
            rem = MAIN_TIMEOUT_SEC - (time.monotonic() - t_main0)
            if rem <= 0:
                raise TimeoutError(f"main worker exceeded {MAIN_TIMEOUT_SEC}s at drifted case {stream_pos}/5120")
            case, O, Q = generate_drifted_case(regime_rngs[reg], reg)
            send_msg(parent_sock, {"case": case}, timeout=rem)
            # Compute exact calibrated ground truth while worker processes this case!
            M_gt, B_gt, C_gt, J_gt, deff = solve_exact_calibrated(dp_lib, case, O, Q)
            rem = MAIN_TIMEOUT_SEC - (time.monotonic() - t_main0)
            if rem <= 0:
                raise TimeoutError(f"main worker exceeded {MAIN_TIMEOUT_SEC}s at drifted case {stream_pos}/5120")
            resp = recv_msg(parent_sock, timeout=rem)
            if resp.get("status") != "ok":
                drifted_hard_fail[reg] += 1
                if len(drifted_first_failures) < 10:
                    drifted_first_failures.append(f"pos={stream_pos}({reg}): {resp.get('error', 'worker error')}")
                continue
            out = resp["out"]
            ok, detail = validate_case_outputs(case, deff, out, resp["ser_bytes"])
            if not ok:
                drifted_hard_fail[reg] += 1
                if len(drifted_first_failures) < 10:
                    drifted_first_failures.append(f"pos={stream_pos}({reg}): {detail}")
                continue
            drifted_hard_pass[reg] += 1
            errs = score_drifted_case(case, M_gt, B_gt, C_gt, J_gt, out["mass"], out["bonds"], out["poses"], out["labels"])
            for ax in "XYBRF":
                regime_errors[reg][ax].append(errs[ax])
            if stream_pos in replay_indices:
                replay_records.append((stream_pos, case, deff, {k: out[k].copy() for k in ("mass", "bonds", "poses", "labels")}))

        # Signal clean shutdown to main worker
        parent_sock.sendall(struct.pack("!Q", 0))
        done_msg = recv_msg(parent_sock, timeout=max(2.0, MAIN_TIMEOUT_SEC - (time.monotonic() - t_main0)))
        if done_msg and "peak_rss_mib" in done_msg:
            main_peak_rss = float(done_msg["peak_rss_mib"])
    except Exception as e:
        main_fatal = str(e)
    finally:
        parent_sock.close()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    main_elapsed = time.monotonic() - t_main0
    if main_fatal is not None or proc.returncode != 0:
        err_msg = main_fatal or f"main worker exited with code {proc.returncode}"
        record_case("main_worker_execution", "drifted_conservation_and_support", False, err_msg)
    else:
        for reg in REGIMES:
            ok_reg = (drifted_hard_fail[reg] == 0 and drifted_hard_pass[reg] == N_DRIFTED_PER_REGIME)
            detail = f"pass={drifted_hard_pass[reg]}/{N_DRIFTED_PER_REGIME}, fail={drifted_hard_fail[reg]}"
            if not ok_reg and drifted_first_failures:
                detail += " | " + "; ".join(drifted_first_failures[:3])
            record_case(f"drifted_hard_{reg}", "drifted_conservation_and_support", ok_reg, detail)

    main_budget_ok = (main_fatal is None) and (main_elapsed <= MAIN_TIMEOUT_SEC) and (main_peak_rss <= MAX_RSS_MIB)
    record_case(
        "main_worker_budget",
        "resource_and_runtime_budgets",
        main_budget_ok,
        f"elapsed={main_elapsed:.2f}s (<= {MAIN_TIMEOUT_SEC}s), rss={main_peak_rss:.1f} MiB (<= {MAX_RSS_MIB} MiB)",
        {"elapsed_sec": round(main_elapsed, 3), "peak_rss_mib": round(main_peak_rss, 2)},
    )

    # 5. Evaluate all 25 quantitative ceilings (5 pooled + 20 per-population)
    quant_table = {}
    for ax in "XYBRF":
        quant_table[ax] = {}
        pop_means = {}
        for reg in REGIMES:
            vals = regime_errors[reg][ax]
            if len(vals) == N_DRIFTED_PER_REGIME and drifted_hard_fail[reg] == 0 and main_fatal is None:
                mean_v = float(np.mean(vals))
                ceil_v = CEILINGS[ax][reg]
                ok_v = mean_v <= ceil_v
                hr = (1.0 - mean_v / ceil_v) * 100.0
                pop_means[reg] = mean_v
                quant_table[ax][reg] = {"score": mean_v, "ceiling": ceil_v, "headroom_pct": round(hr, 2), "pass": ok_v}
                record_case(f"sla_{ax}_{reg}", "quantitative_slas_25_limits", ok_v, f"{mean_v:.6f} <= {ceil_v:.4f} (headroom {hr:+.2f}%)", quant_table[ax][reg])
            else:
                quant_table[ax][reg] = {"score": None, "ceiling": CEILINGS[ax][reg], "headroom_pct": None, "pass": False}
                record_case(f"sla_{ax}_{reg}", "quantitative_slas_25_limits", False, f"incomplete population ({len(vals)}/{N_DRIFTED_PER_REGIME})")
        if len(pop_means) == 4:
            pooled_v = float(np.mean([pop_means[r] for r in REGIMES]))
            ceil_p = CEILINGS[ax]["Pooled"]
            ok_p = pooled_v <= ceil_p
            hr_p = (1.0 - pooled_v / ceil_p) * 100.0
            quant_table[ax]["Pooled"] = {"score": pooled_v, "ceiling": ceil_p, "headroom_pct": round(hr_p, 2), "pass": ok_p}
            record_case(f"sla_{ax}_Pooled", "quantitative_slas_25_limits", ok_p, f"{pooled_v:.6f} <= {ceil_p:.4f} (headroom {hr_p:+.2f}%)", quant_table[ax]["Pooled"])
        else:
            quant_table[ax]["Pooled"] = {"score": None, "ceiling": CEILINGS[ax]["Pooled"], "headroom_pct": None, "pass": False}
            record_case(f"sla_{ax}_Pooled", "quantitative_slas_25_limits", False, "incomplete populations")

    # 6. Fresh second isolated worker: 24-case reverse replay determinism check
    replay_elapsed = 0.0
    replay_peak_rss = 0.0
    if main_fatal is None and len(replay_records) == 24:
        reversed_records = list(reversed(replay_records))
        p_sock, c_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        t_rep0 = time.monotonic()
        r_proc = subprocess.Popen(
            [sys.executable, "-I", worker_script, "stream", str(c_sock.fileno())],
            pass_fds=(c_sock.fileno(),),
            cwd="/workspace",
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        c_sock.close()
        rep_fatal = None
        max_mass_diff = 0.0
        max_bonds_diff = 0.0
        rep_pass_cnt = 0
        rep_fail_details = []
        try:
            r_ready = recv_msg(p_sock, timeout=30.0)
            if not r_ready or r_ready.get("status") != "ready":
                raise RuntimeError(f"replay worker failed startup: {r_ready}")
            for stream_pos, case, deff, main_out in reversed_records:
                rem = REPLAY_TIMEOUT_SEC - (time.monotonic() - t_rep0)
                if rem <= 0:
                    raise TimeoutError(f"replay worker exceeded {REPLAY_TIMEOUT_SEC}s")
                send_msg(p_sock, {"case": case}, timeout=rem)
                rem = REPLAY_TIMEOUT_SEC - (time.monotonic() - t_rep0)
                if rem <= 0:
                    raise TimeoutError(f"replay worker exceeded {REPLAY_TIMEOUT_SEC}s")
                resp = recv_msg(p_sock, timeout=rem)
                if resp.get("status") != "ok":
                    rep_fail_details.append(f"pos={stream_pos}: {resp.get('error')}")
                    continue
                ok_v, det_v = validate_case_outputs(case, deff, resp["out"], resp["ser_bytes"])
                if not ok_v:
                    rep_fail_details.append(f"pos={stream_pos}: {det_v}")
                    continue
                r_out = resp["out"]
                md = float(np.max(np.abs(r_out["mass"] - main_out["mass"])))
                bd = float(np.max(np.abs(r_out["bonds"] - main_out["bonds"])))
                max_mass_diff = max(max_mass_diff, md)
                max_bonds_diff = max(max_bonds_diff, bd)
                ms_ok = canonical_multiset(r_out["poses"], r_out["labels"]) == canonical_multiset(main_out["poses"], main_out["labels"])
                if md <= 1e-12 and bd <= 1e-12 and ms_ok:
                    rep_pass_cnt += 1
                else:
                    rep_fail_details.append(f"pos={stream_pos}: mass_diff={md:.3e}, bonds_diff={bd:.3e}, multiset_eq={ms_ok}")
            p_sock.sendall(struct.pack("!Q", 0))
            r_done = recv_msg(p_sock, timeout=max(2.0, REPLAY_TIMEOUT_SEC - (time.monotonic() - t_rep0)))
            if r_done and "peak_rss_mib" in r_done:
                replay_peak_rss = float(r_done["peak_rss_mib"])
        except Exception as e:
            rep_fatal = str(e)
        finally:
            p_sock.close()
            try:
                r_proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                r_proc.kill()
                r_proc.wait()
        replay_elapsed = time.monotonic() - t_rep0
        rep_ok = (rep_fatal is None) and (r_proc.returncode == 0) and (rep_pass_cnt == 24)
        record_case(
            "reverse_replay_24_cases",
            "reverse_replay_determinism",
            rep_ok,
            f"match={rep_pass_cnt}/24, max_mass_diff={max_mass_diff:.3e}, max_bonds_diff={max_bonds_diff:.3e}" + ("" if rep_ok else f" | {rep_fatal or '; '.join(rep_fail_details[:3])}"),
            {"matched": rep_pass_cnt, "max_mass_diff": max_mass_diff, "max_bonds_diff": max_bonds_diff},
        )
        rep_budget_ok = (rep_fatal is None) and (replay_elapsed <= REPLAY_TIMEOUT_SEC) and (replay_peak_rss <= MAX_RSS_MIB)
        record_case(
            "replay_worker_budget",
            "resource_and_runtime_budgets",
            rep_budget_ok,
            f"elapsed={replay_elapsed:.2f}s (<= {REPLAY_TIMEOUT_SEC}s), rss={replay_peak_rss:.1f} MiB (<= {MAX_RSS_MIB} MiB)",
            {"elapsed_sec": round(replay_elapsed, 3), "peak_rss_mib": round(replay_peak_rss, 2)},
        )
    else:
        record_case("reverse_replay_24_cases", "reverse_replay_determinism", False, f"skipped due to main worker failure (collected {len(replay_records)}/24)")
        record_case("replay_worker_budget", "resource_and_runtime_budgets", False, "skipped due to main worker failure")

    total = len(cases_log)
    n_pass = sum(1 for c in cases_log if c["pass"])
    n_fail = total - n_pass
    reward = 1.0 if (total > 0 and n_fail == 0) else 0.0

    results = {
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "reward": reward,
        "families": families_summary,
        "quantitative": quant_table,
        "timings": {
            "dispatch_sec": round(disp["elapsed_sec"], 3),
            "main_sec": round(main_elapsed, 3),
            "replay_sec": round(replay_elapsed, 3),
            "total_sec": round(time.monotonic() - t_gen0, 3),
        },
        "cases": cases_log,
    }
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(out_dir, "reward.txt"), "w") as f:
        f.write(f"{reward}\n")

    print(f"Verification complete: pass={n_pass}/{total}, fail={n_fail}, reward={reward}, total_sec={results['timings']['total_sec']:.1f}s")
    if n_fail > 0:
        for c in cases_log:
            if not c["pass"]:
                print(f"  FAIL [{c['family']}] {c['id']}: {c['detail']}")


if __name__ == "__main__":
    main()
