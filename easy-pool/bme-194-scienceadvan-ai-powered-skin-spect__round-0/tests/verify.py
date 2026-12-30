"""Independent hidden verifier for line-scan palm hyperspectral reconstruction."""
import ast
import hashlib
import json
import os
import resource
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import torch

TESTS_DIR = Path(__file__).resolve().parent
WORKSPACE = Path("/workspace")
LOG_DIR = Path("/logs/verifier")

sys.path.insert(0, str(TESTS_DIR))
sys.path.insert(0, str(WORKSPACE))

import phantoms  # noqa: E402

IMMUTABLE_SHA256 = {
    "process.py": "15dc7b916c9ad676f65ee246ede51c0bc5fd4d42d7895c1e584293d1e16f7dee",
    "hsi.py": "0ee1f811a06ff520be2f4a442ac0a17f4022c28d6ed303e934a36b6851048462",
    "imaging.py": "ee610322f1d00d7178d6720a91d7ea08b99f5c02752e9c99f2169ff3e4fbdeab",
    "frozen.bin": "406d8ddb953dbe7793119e2405d45d847f3edae78340c3fa679dd4b4548a3220",
}

LIMITS_POOLED = {
    "gain": 0.00240,
    "spectrum": 0.00440,
    "oxygen": 0.02520,
    "loads": 0.01295,
    "detail": 0.02080,
    "response": 0.01385,
}
LIMITS_REGIME = {
    "gain": 0.00360,
    "spectrum": 0.00581,
    "oxygen": 0.03340,
    "loads": 0.01660,
    "detail": 0.02670,
    "response": 0.01990,
}

MEM_LIMIT_BYTES = 3 * 1024 * 1024 * 1024  # 3 GiB
DRIVER_TIMEOUT_SEC = 420.0
PERM_TIMEOUT_SEC = 90.0
SCANS_PER_REGIME = 4
BASE_SEED = 710400


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def strip_method_body(src: str, class_name: str, method_name: str):
    tree = ast.parse(src)
    found = False
    non_stub = False
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method_name:
                    found = True
                    # Check body is not just docstring + NotImplementedError
                    stmts = [
                        s
                        for s in item.body
                        if not (
                            isinstance(s, ast.Expr)
                            and isinstance(s.value, ast.Constant)
                            and isinstance(s.value.value, str)
                        )
                    ]
                    if stmts and not (
                        len(stmts) == 1
                        and isinstance(stmts[0], ast.Raise)
                    ):
                        non_stub = True
                    item.body = []
    return ast.dump(tree, include_attributes=False), found, non_stub


def check_ast_file(filename: str, class_name: str, method_name: str) -> tuple[bool, str]:
    ref_path = TESTS_DIR / "immutable" / filename
    cand_path = WORKSPACE / filename
    if not cand_path.is_file():
        return False, f"Missing {filename}"
    try:
        ref_dump, ref_found, _ = strip_method_body(ref_path.read_text(encoding="utf-8"), class_name, method_name)
        cand_dump, cand_found, cand_non_stub = strip_method_body(
            cand_path.read_text(encoding="utf-8"), class_name, method_name
        )
    except SyntaxError as exc:
        return False, f"SyntaxError in {filename}: {exc}"
    if not (ref_found and cand_found):
        return False, f"Missing {class_name}.{method_name} in {filename}"
    if ref_dump != cand_dump:
        return False, f"AST outside {class_name}.{method_name} body was modified in {filename}"
    if not cand_non_stub:
        return False, f"{class_name}.{method_name} body is still unimplemented"
    return True, "ok"


def run_driver_monitored(directory: Path, timeout_sec: float) -> tuple[int, float, int, str]:
    env = os.environ.copy()
    env.update(
        {
            "PYTHONDONTWRITEBYTECODE": "1",
            "OPENBLAS_NUM_THREADS": "2",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "TORCH_NUM_THREADS": "2",
        }
    )
    cmd = [sys.executable, "-IB", str(WORKSPACE / "process.py"), str(directory)]
    t0 = time.monotonic()
    peak_rss_bytes = 0
    stop_event = threading.Event()

    proc = subprocess.Popen(
        cmd,
        cwd=str(WORKSPACE),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    def poll_mem():
        nonlocal peak_rss_bytes
        status_path = Path(f"/proc/{proc.pid}/status")
        while not stop_event.is_set() and proc.poll() is None:
            try:
                txt = status_path.read_text(encoding="utf-8")
                for line in txt.splitlines():
                    if line.startswith(("VmHWM:", "VmRSS:")):
                        parts = line.split()
                        if len(parts) >= 2:
                            val = int(parts[1]) * 1024
                            if val > peak_rss_bytes:
                                peak_rss_bytes = val
            except OSError:
                break
            stop_event.wait(0.05)

    t = threading.Thread(target=poll_mem, daemon=True)
    t.start()
    timed_out = False
    try:
        out, err = proc.communicate(timeout=timeout_sec)
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
        proc.kill()
        out, err = proc.communicate()
        rc = -9
    finally:
        stop_event.set()
        t.join(timeout=1.0)

    elapsed = time.monotonic() - t0
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    # On Linux ru_maxrss is in KiB
    peak_rss_bytes = max(peak_rss_bytes, int(ru.ru_maxrss) * 1024)
    msg = "timeout" if timed_out else (err.strip()[-600:] if rc != 0 else "ok")
    return rc, elapsed, peak_rss_bytes, msg


def score_scan(scan: dict, G_est: np.ndarray, P_est: np.ndarray, model, imaging_mod) -> dict:
    G_true = scan["G_true"]
    P_true = scan["P_true"]
    R_true = scan["R_true"]
    basis = scan["optics"]["basis"]
    mask = scan["optics"]["mask"]

    R_est = np.exp(-(P_est @ basis.T))

    # 1. Gain
    e_gain = float(np.sqrt(np.mean((np.log(G_est) - np.log(G_true)) ** 2)))

    # 2. Spectrum
    N_true = R_true / np.sum(R_true, axis=-1, keepdims=True)
    N_est = R_est / np.sum(R_est, axis=-1, keepdims=True)
    e_spec = float(100.0 * np.sqrt(np.mean((N_est[mask] - N_true[mask]) ** 2)))

    # 3. Oxygen
    Ht_t = P_true[..., 2] + P_true[..., 3]
    Ht_e = P_est[..., 2] + P_est[..., 3]
    S_t = P_true[..., 2] / Ht_t
    S_e = P_est[..., 2] / Ht_e
    e_oxy = float(np.sqrt(np.mean((S_e[mask] - S_t[mask]) ** 2)))

    # 4. Loads
    L_t = np.stack([Ht_t, P_true[..., 4]], axis=-1)
    L_e = np.stack([Ht_e, P_est[..., 4]], axis=-1)
    e_loads = float(np.sqrt(np.mean((L_e[mask] - L_t[mask]) ** 2)))

    # 5. Detail
    V_t = np.stack([S_t, Ht_t, P_true[..., 4]], axis=-1)
    V_e = np.stack([S_e, Ht_e, P_est[..., 4]], axis=-1)
    mr = mask[:, :-1] & mask[:, 1:]
    md = mask[:-1, :] & mask[1:, :]
    dr = (V_e[:, 1:, :] - V_e[:, :-1, :])[mr] - (V_t[:, 1:, :] - V_t[:, :-1, :])[mr]
    dd = (V_e[1:, :, :] - V_e[:-1, :, :])[md] - (V_t[1:, :, :] - V_t[:-1, :, :])[md]
    e_detail = float(np.sqrt(np.mean(np.concatenate([dr, dd], axis=0) ** 2)))

    # 6. Response (via immutable imaging.py on CPU)
    x_t = imaging_mod.DatasetSuperpixelImage(
        torch.from_numpy(R_true.astype(np.float32)), torch.from_numpy(mask)
    )[0]
    x_e = imaging_mod.DatasetSuperpixelImage(
        torch.from_numpy(R_est.astype(np.float32)), torch.from_numpy(mask)
    )[0]
    batch = torch.cat([x_t, x_e], dim=0)
    with torch.no_grad():
        feats, logits = model({"features": batch})
    weights = (64.0, 16.0, 4.0, 1.0)
    num = 0.0
    for w, f in zip(weights, feats):
        ft = f[0].double()
        fe = f[1].double()
        denom = max(float(torch.linalg.vector_norm(ft)), 1e-8)
        num += w * (float(torch.linalg.vector_norm(fe - ft)) / denom)
    logit_rms = float(torch.sqrt(torch.mean((logits[1].double() - logits[0].double()) ** 2)))
    e_resp = num / 85.0 + 0.02 * logit_rms

    return {
        "gain": e_gain,
        "spectrum": e_spec,
        "oxygen": e_oxy,
        "loads": e_loads,
        "detail": e_detail,
        "response": e_resp,
    }


def validate_outputs(folder: Path, H: int, W: int):
    gain_p = folder / "gain"
    coeff_p = folder / "coeff"
    if not gain_p.is_file() or not coeff_p.is_file():
        return None, None, "Missing gain or coeff output file"
    exp_g_bytes = W * 100 * 8
    exp_p_bytes = H * W * 5 * 8
    if gain_p.stat().st_size != exp_g_bytes:
        return None, None, f"gain size {gain_p.stat().st_size} != {exp_g_bytes}"
    if coeff_p.stat().st_size != exp_p_bytes:
        return None, None, f"coeff size {coeff_p.stat().st_size} != {exp_p_bytes}"

    G = np.fromfile(gain_p, dtype="<f8").reshape(W, 100)
    P = np.fromfile(coeff_p, dtype="<f8").reshape(H, W, 5)
    if not (np.isfinite(G).all() and np.isfinite(P).all()):
        return None, None, "Non-finite value in gain or coeff"
    if float(G.min()) < 0.4 or float(G.max()) > 2.5:
        return None, None, f"Gain out of [0.4, 2.5]: [{G.min():.6g}, {G.max():.6g}]"
    if float(P.min()) < 0.0 or float(P.max()) > 1.0:
        return None, None, f"Coeff out of [0, 1]: [{P.min():.6g}, {P.max():.6g}]"
    ht = P[..., 2] + P[..., 3]
    if float(ht.min()) < 0.1 or float(ht.max()) > 1.0:
        return None, None, f"Ht=P2+P3 out of [0.1, 1]: [{ht.min():.6g}, {ht.max():.6g}]"
    return G, P, "ok"


def main() -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    cases = []
    families = {}
    summary_metrics = {"regimes": {}, "pooled": {}}

    def add_case(family: str, name: str, passed: bool, detail: str = "", extra: dict | None = None):
        rec = {"id": f"{family}/{name}", "family": family, "name": name, "passed": bool(passed), "detail": detail}
        if extra:
            rec.update(extra)
        cases.append(rec)
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # 1. Integrity & anti-bypass checks
    hashes_ok = True
    bad_hashes = []
    for fname, expected in IMMUTABLE_SHA256.items():
        p = WORKSPACE / fname
        if not p.is_file() or sha256_file(p) != expected:
            hashes_ok = False
            bad_hashes.append(fname)
    add_case(
        "integrity_and_anti_bypass",
        "immutable_hashes",
        hashes_ok,
        "ok" if hashes_ok else f"Modified or missing immutable files: {bad_hashes}",
    )

    ok_dp, msg_dp = check_ast_file("DataPath.py", "DataPath", "estimate_gain")
    add_case("integrity_and_anti_bypass", "ast_datapath", ok_dp, msg_dp)

    ok_pi, msg_pi = check_ast_file("run_parameter_images.py", "ParameterImages", "recover")
    add_case("integrity_and_anti_bypass", "ast_parameter_images", ok_pi, msg_pi)

    integrity_passed = hashes_ok and ok_dp and ok_pi

    # Only run candidate execution if immutable files and ASTs are intact
    if integrity_passed:
        with tempfile.TemporaryDirectory(prefix="bme_hsi_eval_") as tmp_str:
            tmp_dir = Path(tmp_str)
            main_dir = tmp_dir / "main"
            main_dir.mkdir()

            # Generate all 48 hidden scans across 12 regimes
            scans = []
            input_hashes = {}
            idx = 0
            for r_idx, (r_name, cfg) in enumerate(phantoms.REGIMES):
                for s_idx in range(SCANS_PER_REGIME):
                    seed = BASE_SEED + r_idx * 100 + s_idx
                    scan = phantoms.generate_scan(seed, cfg)
                    sample_name = f"sample-{idx:02d}"
                    folder = main_dir / sample_name
                    phantoms.write_scan_dir(folder, scan)
                    for in_f in ("scan.dat", "white.dat", "dark.dpic", "optics.npz"):
                        input_hashes[folder / in_f] = sha256_file(folder / in_f)
                    scans.append((r_name, s_idx, sample_name, folder, scan))
                    idx += 1

            # Execute single driver process
            rc, elapsed, peak_rss, err_msg = run_driver_monitored(main_dir, DRIVER_TIMEOUT_SEC)
            add_case(
                "runtime_and_resource_budget",
                "driver_exit_ok",
                rc == 0,
                f"rc={rc}, elapsed={elapsed:.2f}s, msg={err_msg}",
                {"elapsed_sec": round(elapsed, 3)},
            )
            add_case(
                "runtime_and_resource_budget",
                "memory_budget_3gib",
                peak_rss <= MEM_LIMIT_BYTES,
                f"peak_rss_mib={peak_rss / (1024**2):.1f} (limit 3072.0)",
                {"peak_rss_bytes": peak_rss},
            )

            # Verify inputs unmodified
            unmodified = all(sha256_file(p) == h for p, h in input_hashes.items())
            add_case(
                "integrity_and_anti_bypass",
                "inputs_unmodified",
                unmodified,
                "ok" if unmodified else "Candidate modified input files",
            )

            if rc == 0 and unmodified:
                # Validate all 48 outputs
                outputs = {}
                all_valid = True
                invalid_msgs = []
                for r_name, s_idx, sample_name, folder, scan in scans:
                    H, W, _ = scan["raw"].shape
                    G_e, P_e, vmsg = validate_outputs(folder, H, W)
                    if G_e is None:
                        all_valid = False
                        invalid_msgs.append(f"{sample_name}: {vmsg}")
                    else:
                        outputs[sample_name] = (G_e, P_e)
                add_case(
                    "output_validity_and_bounds",
                    "all_48_scans_valid_and_bounded",
                    all_valid,
                    "ok" if all_valid else "; ".join(invalid_msgs[:5]),
                )

                # Determinism & independence check on 2 scans renamed & reversed
                perm_dir = tmp_dir / "perm"
                perm_dir.mkdir()
                probe_indices = [4, 47]  # one from R02, one from R12
                probe_map = [
                    (scans[probe_indices[1]], "sample-a0"),
                    (scans[probe_indices[0]], "sample-z9"),
                ]
                for (_, _, _, _, sc), pname in probe_map:
                    phantoms.write_scan_dir(perm_dir / pname, sc)
                rc_p, _, _, msg_p = run_driver_monitored(perm_dir, PERM_TIMEOUT_SEC)
                det_ok = rc_p == 0 and all_valid
                max_diff = 0.0
                if det_ok:
                    for (_, _, orig_name, _, sc), pname in probe_map:
                        H, W, _ = sc["raw"].shape
                        Gp, Pp, vmsg = validate_outputs(perm_dir / pname, H, W)
                        if Gp is None:
                            det_ok = False
                            msg_p = f"{pname}: {vmsg}"
                            break
                        Go, Po = outputs[orig_name]
                        dg = float(np.max(np.abs(Gp - Go)))
                        dp = float(np.max(np.abs(Pp - Po)))
                        max_diff = max(max_diff, dg, dp)
                    if det_ok and max_diff > 1e-6:
                        det_ok = False
                        msg_p = f"max_abs_diff={max_diff:.3e} > 1e-6"
                add_case(
                    "determinism_and_independence",
                    "reversed_renamed_reproducibility",
                    det_ok,
                    f"max_abs_diff={max_diff:.3e}" if det_ok else f"rc={rc_p}, {msg_p}",
                )

                # Score all 48 scans with frozen ImageModel if all outputs valid
                if all_valid:
                    import imaging  # noqa: E402

                    torch.set_num_threads(2)
                    model = imaging.ImageModel().eval()
                    by_regime = {r_name: [] for r_name, _ in phantoms.REGIMES}
                    for r_name, s_idx, sample_name, folder, scan in scans:
                        G_e, P_e = outputs[sample_name]
                        sc_metrics = score_scan(scan, G_e, P_e, model, imaging)
                        by_regime[r_name].append(sc_metrics)

                    regime_avgs = {}
                    for r_name, _ in phantoms.REGIMES:
                        avg = {
                            m: float(np.mean([x[m] for x in by_regime[r_name]]))
                            for m in LIMITS_REGIME
                        }
                        regime_avgs[r_name] = avg
                        summary_metrics["regimes"][r_name] = avg
                        for m, lim in LIMITS_REGIME.items():
                            val = avg[m]
                            add_case(
                                r_name,
                                m,
                                val <= lim,
                                f"{val:.6f} <= {lim:.6f}",
                                {"value": val, "limit": lim},
                            )

                    pooled = {
                        m: float(np.mean([regime_avgs[r][m] for r, _ in phantoms.REGIMES]))
                        for m in LIMITS_POOLED
                    }
                    summary_metrics["pooled"] = pooled
                    for m, lim in LIMITS_POOLED.items():
                        val = pooled[m]
                        add_case(
                            "pooled_slas",
                            m,
                            val <= lim,
                            f"{val:.6f} <= {lim:.6f}",
                            {"value": val, "limit": lim},
                        )

    total = len(cases)
    n_pass = sum(1 for c in cases if c["passed"])
    n_fail = total - n_pass
    # Require full suite execution (3 integrity + 2 runtime + 1 inputs_unmodified + 1 validity + 1 determinism + 12*6 regime + 6 pooled = 86 checks)
    all_ok = (n_fail == 0) and (total == 86)
    reward = 1.0 if all_ok else 0.0

    results = {
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "families": families,
        "metrics": summary_metrics,
        "cases": cases,
        "reward": reward,
    }
    (LOG_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (LOG_DIR / "reward.txt").write_text(f"{reward}\n", encoding="utf-8")
    print(f"VERIFIER_DONE reward={reward} pass={n_pass}/{total} fail={n_fail}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
