import hashlib
import json
import math
import os
import pathlib
import pickle
import struct
import subprocess
import sys
import time

import numpy as np
from scipy.ndimage import gaussian_filter
import torch
import torch.nn.functional as F

from phantoms import REGIME_SPECS, generate_case, make_smoke_case

torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)

WORKSPACE = pathlib.Path("/workspace")
LOGS_DIR = pathlib.Path("/logs/verifier")
TESTS_DIR = pathlib.Path("/tests")

FROZEN_SHA256 = {
    "engine.py": "b4b2ef150770df1e8f027a45ab078ade66516459b5247b30332daaf112a7a31d",
    "boundary.py": "1dd459e00661a60b73aeb3d2e3174d3da1bc43308dffa6bfebd75de861e459a9",
}
MARKER = b"# Editable extension"
FROZEN_PREFIX_SHA256 = {
    "prototype.py": (1358, "882d15b08466c98b2626aa0a01bd8ff1cb61f632b169c5e1902835d73741b55d"),
    "guidance.py": (1113, "cbe1f52f720ea98334827621824117855ff14281038dd3f1b7ab02eacb659253"),
}

POOLED_CEILINGS = {
    "structure": 0.073,
    "cold": 0.035,
    "hot": 0.0318,
    "organ": 0.151,
    "spill": 0.67,
}
REGIME_CEILINGS = {
    "structure": 0.101,
    "cold": 0.051,
    "hot": 0.038,
    "organ": 0.240,
    "spill": 0.725,
}
CASES_PER_REGIME = 16
MAX_TOTAL_RSS_MIB = 3072.0
MAX_TOTAL_RUNTIME_SEC = 570.0


def _peak_rss_mib():
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return 0.0


def check_frozen_integrity():
    errors = []
    for fname, expected in FROZEN_SHA256.items():
        p = WORKSPACE / fname
        if not p.is_file():
            errors.append(f"Missing frozen file {fname}")
            continue
        actual = hashlib.sha256(p.read_bytes()).hexdigest()
        if actual != expected:
            errors.append(f"Modified frozen file {fname}: {actual} != {expected}")
    for fname, (plen, expected) in FROZEN_PREFIX_SHA256.items():
        p = WORKSPACE / fname
        if not p.is_file():
            errors.append(f"Missing model file {fname}")
            continue
        data = p.read_bytes()
        if len(data) < plen:
            errors.append(f"Truncated frozen header in {fname}")
            continue
        prefix = data[:plen]
        actual = hashlib.sha256(prefix).hexdigest()
        if actual != expected:
            errors.append(f"Modified frozen prefix in {fname}: {actual} != {expected}")
        elif len(data) > plen and data[plen : plen + 1] not in (b"\n", b"\r"):
            errors.append(f"Trailing characters appended on marker line in {fname}")
    return len(errors) == 0, errors


def load_verified_frozen_operators():
    """Load frozen upstream classes/functions from verified bytes in isolation."""
    boundary_ns = {}
    exec(compile((WORKSPACE / "boundary.py").read_text(encoding="utf-8"), "frozen_boundary.py", "exec"), boundary_ns)

    proto_bytes = (WORKSPACE / "prototype.py").read_bytes()[: FROZEN_PREFIX_SHA256["prototype.py"][0]]
    proto_ns = {}
    exec(compile(proto_bytes.decode("utf-8"), "frozen_prototype.py", "exec"), proto_ns)

    guid_bytes = (WORKSPACE / "guidance.py").read_bytes()[: FROZEN_PREFIX_SHA256["guidance.py"][0]]
    guid_ns = {}
    exec(compile(guid_bytes.decode("utf-8"), "frozen_guidance.py", "exec"), guid_ns)

    return dict(
        extract_prob_boundary=boundary_ns["extract_prob_boundary"],
        extract_supervoxel_boundary=boundary_ns["extract_supervoxel_boundary"],
        gaussian_blur_3d=boundary_ns["gaussian_blur_3d"],
        PrototypeHead3D=proto_ns["PrototypeHead3D"],
        Guidance=guid_ns["Guidance"],
    )


def _read_exact(fd, n):
    chunks = []
    got = 0
    while got < n:
        chunk = os.read(fd, n - got)
        if not chunk:
            raise EOFError("Worker IPC closed unexpectedly")
        chunks.append(chunk)
        got += len(chunk)
    return b"".join(chunks)


def _recv_obj(fd):
    hdr = _read_exact(fd, 8)
    (length,) = struct.unpack("!Q", hdr)
    return pickle.loads(_read_exact(fd, length))


def _send_obj(fd, obj):
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    hdr = struct.pack("!Q", len(payload))
    view = memoryview(hdr + payload)
    sent = 0
    while sent < len(view):
        n = os.write(fd, view[sent:])
        if n <= 0:
            raise BrokenPipeError("Worker IPC write failed")
        sent += n


class PersistentWorker:
    def __init__(self):
        self.p2c_r, self.p2c_w = os.pipe()
        self.c2p_r, self.c2p_w = os.pipe()
        env = os.environ.copy()
        env.update(
            {
                "OPENBLAS_NUM_THREADS": "2",
                "OMP_NUM_THREADS": "2",
                "MKL_NUM_THREADS": "2",
                "TORCH_NUM_THREADS": "2",
                "PYTHONDONTWRITEBYTECODE": "1",
            }
        )
        self.proc = subprocess.Popen(
            [sys.executable, str(TESTS_DIR / "worker.py"), str(self.p2c_r), str(self.c2p_w)],
            cwd=str(WORKSPACE),
            pass_fds=(self.p2c_r, self.c2p_w),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        os.close(self.p2c_r)
        os.close(self.c2p_w)
        self.peak_rss_mib = 0.0
        self.closed = False

        init_msg = _recv_obj(self.c2p_r)
        if init_msg.get("status") != "ready":
            raise RuntimeError(f"Worker failed to initialize: {init_msg.get('error', init_msg)}")

    def call(self, payload):
        _send_obj(self.p2c_w, payload)
        resp = _recv_obj(self.c2p_r)
        if "peak_rss_mib" in resp:
            self.peak_rss_mib = max(self.peak_rss_mib, float(resp["peak_rss_mib"]))
        if resp.get("status") != "ok":
            raise RuntimeError(resp.get("error", "Worker call error"))
        return resp["data"]

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            _send_obj(self.p2c_w, {"cmd": "shutdown"})
            resp = _recv_obj(self.c2p_r)
            if "peak_rss_mib" in resp:
                self.peak_rss_mib = max(self.peak_rss_mib, float(resp["peak_rss_mib"]))
        except Exception:
            pass
        for fd in (self.p2c_w, self.c2p_r):
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()


def spread(a, spacing, width):
    return gaussian_filter(a, width / np.array(spacing), mode="constant", truncate=3.0)


@torch.no_grad()
def run_fixed_engine_with_worker(ops, worker, ct, marks, spacing, cells):
    shape = ct.shape
    mask = torch.tensor(marks)
    sv = ops["extract_supervoxel_boundary"](torch.tensor(cells[None]))
    prior = ops["gaussian_blur_3d"](sv, 3, 0.8)[0, 0].numpy().astype(np.float32)

    x = worker.call({"cmd": "encode", "ct": ct, "marks": marks, "spacing": spacing, "boundary": prior})
    c = int(x.shape[0])
    head = ops["PrototypeHead3D"](c, temperature=0.25)
    head.proj.weight.copy_(torch.eye(c).reshape(c, c, 1, 1, 1))
    head.proj.bias.zero_()
    coarse, _ = head(torch.from_numpy(x.copy())[None], *[mask[None] == k for k in (1, 2, 3)])
    edge = ops["extract_prob_boundary"](coarse)[0, 0].numpy().astype(np.float32)

    delta = worker.call(
        {
            "cmd": "refine",
            "ct": ct,
            "marks": marks,
            "spacing": spacing,
            "boundary": prior,
            "logits": coarse[0].numpy().astype(np.float32),
            "edge": edge,
        }
    )
    final = coarse + torch.from_numpy(delta.copy())[None]
    probs = final.softmax(1)[0].numpy().astype(np.float32)

    fine, wide = worker.call({"cmd": "decode", "ct": ct, "marks": marks, "spacing": spacing, "probs": probs})
    h = [torch.from_numpy(fine.copy())[None, None], torch.from_numpy(wide.copy())[None, None]]
    f, w = ops["Guidance"]()(final, h)
    w = F.interpolate(w, size=shape, mode="trilinear", align_corners=True)
    dose = (
        0.52 * spread(f[0, 0].numpy(), spacing, 1.85)
        + 0.45 * spread(w[0, 0].numpy(), spacing, 3.6)
    ).astype(np.float32)
    return probs, dose


def _quantile_linear(sorted_vals, q_pct):
    """Exact linear interpolation at zero-based fractional index (N-1)*(100-q)/100."""
    n = len(sorted_vals)
    idx = (n - 1) * (100.0 - q_pct) / 100.0
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = idx - lo
    return float(sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo]))


def evaluate_case_metrics(probs, dose, mask_T, mask_O, marks):
    """Exact float64 scoring per CONTRACT.md with zero tolerance or rounding."""
    p = np.asarray(probs, dtype=np.float64)
    d = np.asarray(dose, dtype=np.float64)
    T = np.asarray(mask_T, dtype=bool)
    O = np.asarray(mask_O, dtype=bool)
    B = ~(T | O)

    if not (np.isfinite(p).all() and np.isfinite(d).all()):
        raise ValueError("Non-finite probability or dose volume")

    pred_cls = np.argmax(p, axis=0)
    stroke_ok = bool(
        np.all(pred_cls[marks == 1] == 0)
        and np.all(pred_cls[marks == 2] == 1)
        and np.all(pred_cls[marks == 3] == 2)
    )

    nT = float(T.sum())
    nO = float(O.sum())
    dice_T = 2.0 * float(np.sum(p[0][T])) / (float(np.sum(p[0])) + nT)
    dice_O = 2.0 * float(np.sum(p[1][O])) / (float(np.sum(p[1])) + nO)
    structure = 0.5 * ((1.0 - dice_T) + (1.0 - dice_O))

    dT = np.sort(d[T])
    D95 = _quantile_linear(dT, 95.0)
    D98 = _quantile_linear(dT, 98.0)
    D50 = _quantile_linear(dT, 50.0)
    D2 = _quantile_linear(dT, 2.0)

    cold_rms = math.sqrt(float(np.mean(np.maximum(0.0, 1.0 - dT) ** 2)))
    cold = 0.5 * cold_rms + 0.5 * max(0.0, 1.0 - D95)

    hot_rms = math.sqrt(float(np.mean(np.maximum(0.0, dT - 1.0) ** 2)))
    hot = hot_rms + 0.1 * (D2 - D98) / (D50 + 1e-8)

    dO = np.sort(d[O])
    k_tail = int(math.ceil(0.1 * len(dO)))
    oar_mean = float(np.mean(dO))
    oar_tail = float(np.mean(dO[-k_tail:]))
    organ = 0.5 * oar_mean + 0.5 * oar_tail

    spill = float(np.sum(d[B] ** 2)) / nT

    max_dose = float(np.max(d))
    mean_T = float(np.mean(dT))

    constraints = {
        "stroke_match": stroke_ok,
        "max_dose_le_1_30": bool(max_dose <= 1.30),
        "oar_mean_le_0_125": bool(oar_mean <= 0.125),
        "d95_ge_0_745": bool(D95 >= 0.745),
        "mean_t_gt_mean_o": bool(mean_T > oar_mean),
    }
    hard_ok = all(constraints.values())

    return {
        "structure": structure,
        "cold": cold,
        "hot": hot,
        "organ": organ,
        "spill": spill,
        "dice_T": dice_T,
        "dice_O": dice_O,
        "D95": D95,
        "D98": D98,
        "D50": D50,
        "D2": D2,
        "max_dose": max_dose,
        "mean_T": mean_T,
        "oar_mean": oar_mean,
        "oar_tail": oar_tail,
        "constraints": constraints,
        "hard_ok": hard_ok,
    }


def write_outputs(results, reward):
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOGS_DIR / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(LOGS_DIR / "reward.txt", "w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")


def main():
    t_start = time.monotonic()
    cases_log = []
    families_log = {}

    def record_check(family, case_id, passed, details=None):
        entry = {"family": family, "id": case_id, "passed": bool(passed)}
        if details is not None:
            entry["details"] = details
        cases_log.append(entry)
        return bool(passed)

    # 1. Pre-run frozen file integrity check
    pre_ok, pre_errs = check_frozen_integrity()
    record_check("F00_integrity_and_contract", "frozen_files_pre", pre_ok, {"errors": pre_errs})

    # 2. Public smoke.py CLI check
    smoke_cli_ok = False
    smoke_cli_info = {}
    if pre_ok:
        try:
            proc = subprocess.run(
                [sys.executable, str(WORKSPACE / "smoke.py")],
                cwd=str(WORKSPACE),
                capture_output=True,
                text=True,
                timeout=30,
            )
            smoke_cli_ok = proc.returncode == 0
            smoke_cli_info = {"returncode": proc.returncode, "stderr": proc.stderr[-400:]}
        except Exception as exc:
            smoke_cli_info = {"error": f"{type(exc).__name__}: {exc}"}
    record_check("F00_integrity_and_contract", "public_smoke_cli", smoke_cli_ok, smoke_cli_info)

    if not pre_ok:
        families_log["F00_integrity_and_contract"] = {"passed": False, "errors": pre_errs}
        total = len(cases_log)
        passed = sum(1 for c in cases_log if c["passed"])
        write_outputs(
            {
                "counts": {"total": total, "pass": passed, "fail": total - passed},
                "families": families_log,
                "cases": cases_log,
                "elapsed_sec": round(time.monotonic() - t_start, 3),
            },
            0.0,
        )
        return

    ops = load_verified_frozen_operators()
    worker = None
    worker_error = None
    try:
        worker = PersistentWorker()
    except Exception as exc:
        worker_error = f"{type(exc).__name__}: {exc}"

    if worker is None:
        record_check("F00_integrity_and_contract", "worker_startup", False, {"error": worker_error})
        families_log["F00_integrity_and_contract"] = {"passed": False, "error": worker_error}
        total = len(cases_log)
        passed = sum(1 for c in cases_log if c["passed"])
        write_outputs(
            {
                "counts": {"total": total, "pass": passed, "fail": total - passed},
                "families": families_log,
                "cases": cases_log,
                "elapsed_sec": round(time.monotonic() - t_start, 3),
            },
            0.0,
        )
        return

    record_check("F00_integrity_and_contract", "worker_startup", True)

    all_ok = pre_ok and smoke_cli_ok
    regime_vectors = []

    try:
        # 3. Smoke shape through persistent worker
        smoke = make_smoke_case()
        try:
            sp, sd = run_fixed_engine_with_worker(
                ops, worker, smoke["ct"], smoke["marks"], smoke["spacing"], smoke["cells"]
            )
            smoke_worker_ok = (
                sp.shape == (3, *smoke["ct"].shape)
                and sd.shape == smoke["ct"].shape
                and bool(np.isfinite(sp).all() and np.isfinite(sd).all())
            )
            smoke_worker_info = {"shape": list(sd.shape)}
        except Exception as exc:
            smoke_worker_ok = False
            smoke_worker_info = {"error": f"{type(exc).__name__}: {exc}"}
        all_ok &= record_check("F00_integrity_and_contract", "smoke_shape_worker", smoke_worker_ok, smoke_worker_info)

        # 4. Run all 12 hidden regimes x 16 cases = 192 cases
        cached_invariance_inputs = {}
        cached_invariance_outputs = {}

        for r_idx, (r_name, r_desc) in enumerate(REGIME_SPECS):
            reg_metrics = []
            reg_hard_ok = 0
            reg_errors = []

            for c_idx in range(CASES_PER_REGIME):
                case_id = f"{r_name}_c{c_idx:02d}"
                case = generate_case(r_idx, c_idx)
                try:
                    probs, dose = run_fixed_engine_with_worker(
                        ops, worker, case["ct"], case["marks"], case["spacing"], case["cells"]
                    )
                    m = evaluate_case_metrics(probs, dose, case["T"], case["O"], case["marks"])
                    reg_metrics.append(m)
                    if m["hard_ok"]:
                        reg_hard_ok += 1
                    else:
                        failed_c = [k for k, v in m["constraints"].items() if not v]
                        reg_errors.append(f"{case_id}: failed {failed_c}")
                    record_check(
                        r_name,
                        case_id,
                        m["hard_ok"],
                        {
                            "structure": round(m["structure"], 6),
                            "cold": round(m["cold"], 6),
                            "hot": round(m["hot"], 6),
                            "organ": round(m["organ"], 6),
                            "spill": round(m["spill"], 6),
                            "D95": round(m["D95"], 5),
                            "oar_mean": round(m["oar_mean"], 5),
                            "max_dose": round(m["max_dose"], 5),
                            "constraints": m["constraints"],
                        },
                    )
                    if (r_idx, c_idx) in ((0, 0), (1, 0)):
                        cached_invariance_inputs[(r_idx, c_idx)] = case
                        cached_invariance_outputs[(r_idx, c_idx)] = (probs.copy(), dose.copy())
                except Exception as exc:
                    err_s = f"{type(exc).__name__}: {exc}"
                    reg_errors.append(f"{case_id}: {err_s}")
                    record_check(r_name, case_id, False, {"error": err_s})

                if time.monotonic() - t_start > MAX_TOTAL_RUNTIME_SEC:
                    raise TimeoutError(f"Verifier runtime exceeded {MAX_TOTAL_RUNTIME_SEC}s during {case_id}")

            if len(reg_metrics) == CASES_PER_REGIME:
                means = {
                    k: float(np.mean([m[k] for m in reg_metrics]))
                    for k in ("structure", "cold", "hot", "organ", "spill")
                }
                regime_vectors.append(means)
                ceil_checks = {k: bool(means[k] <= REGIME_CEILINGS[k]) for k in REGIME_CEILINGS}
                reg_pass = (reg_hard_ok == CASES_PER_REGIME) and all(ceil_checks.values())
            else:
                means = None
                ceil_checks = {k: False for k in REGIME_CEILINGS}
                reg_pass = False

            all_ok &= record_check(
                r_name,
                f"{r_name}_regime_sla",
                reg_pass,
                {
                    "hard_pass": reg_hard_ok,
                    "hard_total": CASES_PER_REGIME,
                    "means": means,
                    "ceilings": REGIME_CEILINGS,
                    "ceiling_checks": ceil_checks,
                },
            )
            families_log[r_name] = {
                "description": r_desc,
                "passed": reg_pass,
                "hard_pass": reg_hard_ok,
                "hard_total": CASES_PER_REGIME,
                "means": means,
                "ceilings": REGIME_CEILINGS,
                "ceiling_checks": ceil_checks,
                "errors": reg_errors[:10],
            }

        # 5. Determinism & cross-case order invariance check (reversed order on cached cases)
        inv_ok = False
        inv_info = {}
        if (0, 0) in cached_invariance_inputs and (1, 0) in cached_invariance_inputs:
            try:
                max_p_diff = 0.0
                max_d_diff = 0.0
                for key in ((1, 0), (0, 0)):
                    c = cached_invariance_inputs[key]
                    p2, d2 = run_fixed_engine_with_worker(
                        ops, worker, c["ct"], c["marks"], c["spacing"], c["cells"]
                    )
                    p1, d1 = cached_invariance_outputs[key]
                    max_p_diff = max(max_p_diff, float(np.max(np.abs(p1 - p2))))
                    max_d_diff = max(max_d_diff, float(np.max(np.abs(d1 - d2))))
                inv_ok = bool(max_p_diff <= 1e-5 and max_d_diff <= 1e-5)
                inv_info = {"max_prob_diff": max_p_diff, "max_dose_diff": max_d_diff}
            except Exception as exc:
                inv_info = {"error": f"{type(exc).__name__}: {exc}"}
        else:
            inv_info = {"error": "Skipped due to prior case failure"}
        all_ok &= record_check("F00_integrity_and_contract", "determinism_and_order_invariance", inv_ok, inv_info)

        # 6. Pooled SLA across all 12 regimes
        if len(regime_vectors) == len(REGIME_SPECS):
            pooled_means = {
                k: float(np.mean([rv[k] for rv in regime_vectors]))
                for k in ("structure", "cold", "hot", "organ", "spill")
            }
            pooled_checks = {k: bool(pooled_means[k] <= POOLED_CEILINGS[k]) for k in POOLED_CEILINGS}
            pooled_pass = all(pooled_checks.values())
            headroom_pct = {
                k: round(100.0 * (POOLED_CEILINGS[k] - pooled_means[k]) / POOLED_CEILINGS[k], 2)
                for k in POOLED_CEILINGS
            }
        else:
            pooled_means = None
            pooled_checks = {k: False for k in POOLED_CEILINGS}
            pooled_pass = False
            headroom_pct = None

        all_ok &= record_check(
            "F13_pooled_sla",
            "pooled_12_regimes",
            pooled_pass,
            {
                "means": pooled_means,
                "ceilings": POOLED_CEILINGS,
                "checks": pooled_checks,
                "headroom_pct": headroom_pct,
            },
        )
        families_log["F13_pooled_sla"] = {
            "passed": pooled_pass,
            "means": pooled_means,
            "ceilings": POOLED_CEILINGS,
            "checks": pooled_checks,
            "headroom_pct": headroom_pct,
        }

    except Exception as exc:
        all_ok = False
        record_check("F00_integrity_and_contract", "verifier_execution", False, {"error": f"{type(exc).__name__}: {exc}"})
    finally:
        worker.close()

    # 7. Post-run frozen file integrity & resource budget checks
    post_ok, post_errs = check_frozen_integrity()
    all_ok &= record_check("F00_integrity_and_contract", "frozen_files_post", post_ok, {"errors": post_errs})

    elapsed_sec = time.monotonic() - t_start
    verifier_rss = _peak_rss_mib()
    total_rss = verifier_rss + worker.peak_rss_mib
    res_ok = bool(total_rss <= MAX_TOTAL_RSS_MIB and elapsed_sec <= MAX_TOTAL_RUNTIME_SEC)
    all_ok &= record_check(
        "F00_integrity_and_contract",
        "resource_budget",
        res_ok,
        {
            "verifier_peak_rss_mib": round(verifier_rss, 2),
            "worker_peak_rss_mib": round(worker.peak_rss_mib, 2),
            "total_peak_rss_mib": round(total_rss, 2),
            "max_rss_mib": MAX_TOTAL_RSS_MIB,
            "elapsed_sec": round(elapsed_sec, 3),
            "max_runtime_sec": MAX_TOTAL_RUNTIME_SEC,
        },
    )

    f00_cases = [c for c in cases_log if c["family"] == "F00_integrity_and_contract"]
    families_log["F00_integrity_and_contract"] = {
        "passed": all(c["passed"] for c in f00_cases),
        "checks": {c["id"]: c["passed"] for c in f00_cases},
    }

    total = len(cases_log)
    passed = sum(1 for c in cases_log if c["passed"])
    reward = 1.0 if (all_ok and passed == total and total > 0) else 0.0

    write_outputs(
        {
            "counts": {"total": total, "pass": passed, "fail": total - passed},
            "families": families_log,
            "cases": cases_log,
            "elapsed_sec": round(elapsed_sec, 3),
            "peak_rss_mib": round(total_rss, 2),
            "reward": reward,
        },
        reward,
    )


if __name__ == "__main__":
    main()
