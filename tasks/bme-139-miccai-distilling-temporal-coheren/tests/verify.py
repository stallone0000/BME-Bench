"""Independent hidden verifier for causal single-frame TRUS calibration."""
import hashlib
import json
import math
import os
import pickle
import pwd
import shutil
import struct
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np
from scipy import ndimage
from scipy.special import expit
import torch

# Ensure /tests is importable; snapshot will be imported only inside the isolated worker
TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_DIR = os.environ.get("BME_WORKSPACE", "/workspace")
LOG_DIR = os.environ.get("BME_LOG_DIR", "/logs/verifier")

# Fixed immutable starter modules are also needed for engine.adapt / deploy in the grader
sys.path.insert(0, WORKSPACE_DIR)
sys.path.insert(0, TESTS_DIR)

CASES_PER_REGIME = 8
MAX_RSS_MIB = 3072.0
CAUSALITY_TOL = 1e-5

POOLED_CEILINGS = {
    "motion": 0.151,
    "strain": 0.0195,
    "supervision": 0.0390,
    "overlap": 0.0158,
    "flicker": 0.0430,
    "tail": 0.152,
}

REGIME_CEILINGS = {
    "motion": 0.190,
    "strain": 0.0294,
    "supervision": 0.0510,
    "overlap": 0.0216,
    "flicker": 0.0520,
    "tail": 0.202,
}

EDITABLE_FILES = {
    "src/utils/ultrasound_flow.py",
    "src/train.py",
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_starter_hashes():
    hashes = {}
    with open(os.path.join(TESTS_DIR, "sources.sha256"), "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            digest, rel = line.split(None, 1)
            hashes[rel.strip()] = digest.strip()
    return hashes


def read_rss_mib(pid):
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        return 0.0
    return 0.0


def verify_snapshot_and_copy(starter_hashes):
    immut_errors = []
    edit_errors = []
    for rel, expected in sorted(starter_hashes.items()):
        full = os.path.join(WORKSPACE_DIR, rel)
        if not os.path.exists(full):
            msg = f"missing:{rel}"
            (edit_errors if rel in EDITABLE_FILES else immut_errors).append(msg)
            continue
        if os.path.islink(full) or not os.path.isfile(full):
            msg = f"not_regular_file:{rel}"
            (edit_errors if rel in EDITABLE_FILES else immut_errors).append(msg)
            continue
        actual = sha256_file(full)
        if rel in EDITABLE_FILES:
            if actual == expected:
                edit_errors.append(f"unchanged_starter:{rel}")
        else:
            if actual != expected:
                immut_errors.append(f"modified_immutable:{rel}")

    snap_dir = tempfile.mkdtemp(prefix="bme_snap_")
    os.chmod(snap_dir, 0o755)
    for rel in sorted(starter_hashes.keys()):
        src_path = os.path.join(WORKSPACE_DIR, rel)
        if os.path.isfile(src_path) and not os.path.islink(src_path):
            dst_path = os.path.join(snap_dir, rel)
            os.makedirs(os.path.dirname(dst_path), exist_ok=True)
            shutil.copyfile(src_path, dst_path)
            os.chmod(dst_path, 0o444)

    # Copy worker script into snapshot directory so nobody can execute it without reading /tests
    worker_dst = os.path.join(snap_dir, "_worker.py")
    shutil.copyfile(os.path.join(TESTS_DIR, "worker.py"), worker_dst)
    os.chmod(worker_dst, 0o444)

    for root, dirs, _files in os.walk(snap_dir):
        os.chmod(root, 0o555)
        for d in dirs:
            os.chmod(os.path.join(root, d), 0o555)

    return snap_dir, immut_errors, edit_errors


class IsolatedWorker:
    def __init__(self, snap_dir):
        self.snap_dir = snap_dir
        self.proc = None
        self.peak_rss_mib = 0.0

    def start(self):
        env = {
            "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
            "PYTHONPATH": self.snap_dir,
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "HOME": "/tmp",
        }
        preexec = None
        if os.geteuid() == 0:
            try:
                pw = pwd.getpwnam("nobody")
                uid, gid = pw.pw_uid, pw.pw_gid
                def _drop():
                    os.setgid(gid)
                    os.setuid(uid)
                preexec = _drop
            except KeyError:
                preexec = None

        self.proc = subprocess.Popen(
            [sys.executable, os.path.join(self.snap_dir, "_worker.py")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=self.snap_dir,
            env=env,
            preexec_fn=preexec,
        )
        resp = self._recv()
        if not resp.get("ok"):
            raise RuntimeError(f"Worker startup failed: {resp}")

    def _recv(self):
        hdr = self._read_exact(4)
        if hdr is None:
            err = self.proc.stderr.read().decode("utf-8", errors="replace") if self.proc else ""
            raise RuntimeError(f"Worker closed stdout unexpectedly. stderr={err[-1000:]}")
        (length,) = struct.unpack(">I", hdr)
        raw = self._read_exact(length)
        if raw is None:
            raise RuntimeError("Worker truncated IPC payload")
        return pickle.loads(raw)

    def _read_exact(self, n):
        chunks = []
        rem = n
        while rem > 0:
            b = self.proc.stdout.read(rem)
            if not b:
                return None
            chunks.append(b)
            rem -= len(b)
        return b"".join(chunks)

    def call(self, images, teacher, flipped, features):
        payload = pickle.dumps(
            {
                "cmd": "run",
                "images": images,
                "teacher": teacher,
                "flipped": flipped,
                "features": features,
            },
            protocol=pickle.HIGHEST_PROTOCOL,
        )
        self.proc.stdin.write(struct.pack(">I", len(payload)) + payload)
        self.proc.stdin.flush()
        resp = self._recv()
        rss = read_rss_mib(os.getpid()) + read_rss_mib(self.proc.pid)
        if rss > self.peak_rss_mib:
            self.peak_rss_mib = rss
        return resp

    def close(self):
        if self.proc is not None:
            try:
                self.proc.stdin.write(struct.pack(">I", 0))
                self.proc.stdin.flush()
            except Exception:
                pass
            try:
                self.proc.wait(timeout=3)
            except Exception:
                self.proc.kill()
                self.proc.wait()
            self.proc = None


def validate_outputs(flow, soft, T, H, W):
    if not isinstance(flow, np.ndarray) or flow.dtype != np.float32 or flow.shape != (T - 1, 2, H, W):
        return f"bad_flow_type_shape:{type(flow).__name__}:{getattr(flow, 'dtype', None)}:{getattr(flow, 'shape', None)}"
    if not isinstance(soft, np.ndarray) or soft.dtype != np.float32 or soft.shape != (T, H, W):
        return f"bad_soft_type_shape:{type(soft).__name__}:{getattr(soft, 'dtype', None)}:{getattr(soft, 'shape', None)}"
    if not np.isfinite(flow).all():
        return "nonfinite_flow"
    if not np.isfinite(soft).all():
        return "nonfinite_soft"
    if float(flow.min()) < -24.0 or float(flow.max()) > 24.0:
        return f"flow_out_of_range:[{float(flow.min()):.3f},{float(flow.max()):.3f}]"
    if float(soft.min()) < 0.0 or float(soft.max()) > 1.0:
        return f"soft_out_of_range:[{float(soft.min()):.4f},{float(soft.max()):.4f}]"
    return None


def check_betti(mask_bool):
    # 4-connectivity structure
    conn4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32)
    _, beta0 = ndimage.label(mask_bool, structure=conn4)
    bg_labels, n_bg = ndimage.label(~mask_bool, structure=conn4)
    border_labels = set()
    border_labels.update(bg_labels[0, :].tolist())
    border_labels.update(bg_labels[-1, :].tolist())
    border_labels.update(bg_labels[:, 0].tolist())
    border_labels.update(bg_labels[:, -1].tolist())
    border_labels.discard(0)
    beta1 = n_bg - len(border_labels)
    return int(beta0), int(beta1)


def evaluate_case_metrics(case, flow, soft, adapt_fn, deploy_fn, warp_fn):
    cal = case["cal"]
    dep = case["dep"]
    Z_cal = cal["Z"]
    true_flow_cal = cal["true_flow"]
    Z_dep = dep["Z"]
    true_flow_dep = dep["true_flow"]

    # 1. Diffeomorphic conservation on calibration pairs
    df_dy, df_dx = np.gradient(flow, axis=(2, 3))
    ux, uy = df_dx[:, 0], df_dy[:, 0]
    vx, vy = df_dx[:, 1], df_dy[:, 1]
    jac_det = (1.0 - ux) * (1.0 - vy) - uy * vx
    jac_min = float(jac_det.min())
    jac_max = float(jac_det.max())
    diffeo_ok = (jac_min >= 0.55) and (jac_max <= 1.55)

    # 2. Motion and Strain on Z >= -5, frames 1..11
    mask_cal = Z_cal[1:] >= -5.0
    diff_f = flow - true_flow_cal
    motion_err = float(np.sqrt(diff_f[:, 0] ** 2 + diff_f[:, 1] ** 2)[mask_cal].astype(np.float64).mean())

    dt_dy, dt_dx = np.gradient(true_flow_cal, axis=(2, 3))
    strain_sq = (
        (ux - dt_dx[:, 0]) ** 2
        + (uy - dt_dy[:, 0]) ** 2
        + (vx - dt_dx[:, 1]) ** 2
        + (vy - dt_dy[:, 1]) ** 2
    )
    strain_err = float(np.sqrt(strain_sq)[mask_cal].astype(np.float64).mean())

    # 3. Supervision on -3 <= Z <= 3, frames 0..11
    band_cal = (Z_cal >= -3.0) & (Z_cal <= 3.0)
    ideal_cal = expit(Z_cal).astype(np.float32)
    sup_err = float(np.abs(soft - ideal_cal)[band_cal].astype(np.float64).mean())

    # 4. Fixed upstream adaptation + single-frame deployment
    w = adapt_fn(
        cal["images"],
        cal["teacher"],
        cal["restored"],
        cal["features"],
        flow,
        soft,
    )
    with torch.no_grad():
        L_dep = deploy_fn(
            torch.from_numpy(dep["images"]),
            torch.from_numpy(dep["teacher"]),
            torch.from_numpy(dep["features"]),
            w,
        ).numpy().astype(np.float32)

    if not np.isfinite(L_dep).all():
        return None, "nonfinite_deployed_logits"

    P_dep = expit(L_dep).astype(np.float32)
    ideal_dep = expit(Z_dep).astype(np.float32)
    E_dep = (P_dep - ideal_dep).astype(np.float32)

    M_dep = L_dep > 0.0
    G_dep = Z_dep > 0.0

    # Overlap, Betti, Volume conservation, Worst-frame overlap
    frame_overlaps = []
    max_vol_err = 0.0
    max_frame_ov = 0.0
    betti_ok = True
    betti_fail_info = None

    for t in range(Z_dep.shape[0]):
        mt = M_dep[t]
        gt = G_dep[t]
        m_cnt = int(mt.sum())
        g_cnt = int(gt.sum())
        xor_cnt = int(np.logical_xor(mt, gt).sum())
        ov = float(xor_cnt) / float(m_cnt + g_cnt) if (m_cnt + g_cnt) > 0 else 1.0
        vol_err = abs((float(m_cnt) / float(g_cnt)) - 1.0)
        frame_overlaps.append(ov)
        if ov > max_frame_ov:
            max_frame_ov = ov
        if vol_err > max_vol_err:
            max_vol_err = vol_err
        b0, b1 = check_betti(mt)
        if b0 != 1 or b1 != 0:
            betti_ok = False
            if betti_fail_info is None:
                betti_fail_info = f"t={t}:b0={b0},b1={b1}"

    overlap_err = float(np.mean(frame_overlaps))
    vol_ok = max_vol_err <= 0.10
    worst_ov_ok = max_frame_ov <= 0.065

    # Flicker on -3 <= Z <= 3 in current deployment frames 1..9 using TRUE flow
    with torch.no_grad():
        E_prev_warp = warp_fn(
            torch.from_numpy(E_dep[:-1, None]),
            torch.from_numpy(true_flow_dep),
        )[:, 0].numpy().astype(np.float32)
    band_dep_1 = (Z_dep[1:] >= -3.0) & (Z_dep[1:] <= 3.0)
    flicker_err = float(np.abs(E_dep[1:] - E_prev_warp)[band_dep_1].astype(np.float64).mean())

    # Tail: ceil(0.95 * (N - 1)) on sorted ascending |E| over -3 <= Z <= 3, frames 0..9
    band_dep_all = (Z_dep >= -3.0) & (Z_dep <= 3.0)
    abs_e = np.sort(np.abs(E_dep[band_dep_all]).astype(np.float64))
    n_vals = len(abs_e)
    idx_tail = int(math.ceil(0.95 * (n_vals - 1)))
    tail_err = float(abs_e[idx_tail])

    metrics = {
        "motion": motion_err,
        "strain": strain_err,
        "supervision": sup_err,
        "overlap": overlap_err,
        "flicker": flicker_err,
        "tail": tail_err,
        "jac_min": jac_min,
        "jac_max": jac_max,
        "max_vol_err": max_vol_err,
        "max_frame_overlap": max_frame_ov,
        "diffeo_ok": diffeo_ok,
        "betti_ok": betti_ok,
        "betti_fail_info": betti_fail_info,
        "vol_ok": vol_ok,
        "worst_ov_ok": worst_ov_ok,
    }
    if not all(math.isfinite(metrics[k]) for k in ("motion", "strain", "supervision", "overlap", "flicker", "tail")):
        return None, "nonfinite_metric"
    return metrics, None


def write_results(results, reward):
    os.makedirs(LOG_DIR, exist_ok=True)
    with open(os.path.join(LOG_DIR, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(LOG_DIR, "reward.txt"), "w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")


def main():
    t0 = time.monotonic()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)

    checks = []
    families = {}

    def record(name, family, passed, detail=""):
        checks.append({"name": name, "family": family, "passed": bool(passed), "detail": detail})
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    starter_hashes = load_starter_hashes()
    snap_dir = None
    worker = None

    try:
        snap_dir, immut_errors, edit_errors = verify_snapshot_and_copy(starter_hashes)
        record(
            "snapshot_immutable_files",
            "integrity",
            len(immut_errors) == 0,
            "ok" if not immut_errors else ";".join(immut_errors),
        )
        record(
            "snapshot_editable_files",
            "integrity",
            len(edit_errors) == 0,
            "ok" if not edit_errors else ";".join(edit_errors),
        )

        # If immutable files were tampered with, we cannot trust src.engine / src.utils.util
        if immut_errors:
            total = len(checks)
            passed = sum(1 for c in checks if c["passed"])
            write_results(
                {
                    "counts": {"total": total, "pass": passed, "fail": total - passed},
                    "families": families,
                    "cases": checks,
                    "elapsed_sec": round(time.monotonic() - t0, 3),
                },
                0.0,
            )
            return 0

        # Import verified immutable modules and hidden phantom generator
        from src.engine import adapt, deploy
        from src.utils.util import warp_image_with_flow
        import phantom

        worker = IsolatedWorker(snap_dir)
        worker.start()

        regime_metrics = {}
        audit_refs = {}

        for r_idx, spec in enumerate(phantom.REGIME_SPECS):
            r_name = spec["name"]
            r_list = []
            for c_idx in range(CASES_PER_REGIME):
                case = phantom.generate_case(r_idx, c_idx)
                cal = case["cal"]
                resp = worker.call(cal["images"], cal["teacher"], cal["flipped"], cal["features"])
                case_id = f"{r_name}_c{c_idx}"

                if not resp.get("ok"):
                    record(case_id, f"regime:{r_name}", False, f"worker_error:{resp.get('error')}")
                    continue

                flow, soft = resp["flow"], resp["soft"]
                val_err = validate_outputs(flow, soft, phantom.T_CAL, phantom.H, phantom.W)
                if val_err is not None:
                    record(case_id, f"regime:{r_name}", False, val_err)
                    continue

                # Save first two cases of each regime for causality & donor perturbation audits
                if c_idx == 0:
                    audit_refs[r_idx] = (case, flow.copy(), soft.copy())
                elif c_idx == 1:
                    audit_refs[(r_idx, "donor")] = case

                metrics, eval_err = evaluate_case_metrics(
                    case, flow, soft, adapt, deploy, warp_image_with_flow
                )
                if eval_err is not None:
                    record(case_id, f"regime:{r_name}", False, eval_err)
                    continue

                barriers = []
                if not metrics["diffeo_ok"]:
                    barriers.append(f"jac=[{metrics['jac_min']:.3f},{metrics['jac_max']:.3f}]")
                if not metrics["betti_ok"]:
                    barriers.append(f"betti:{metrics['betti_fail_info']}")
                if not metrics["vol_ok"]:
                    barriers.append(f"vol={metrics['max_vol_err']:.4f}")
                if not metrics["worst_ov_ok"]:
                    barriers.append(f"worst_ov={metrics['max_frame_overlap']:.4f}")

                passed = len(barriers) == 0
                detail = (
                    f"mot={metrics['motion']:.4f},str={metrics['strain']:.5f},"
                    f"sup={metrics['supervision']:.4f},ov={metrics['overlap']:.4f},"
                    f"flk={metrics['flicker']:.4f},tail={metrics['tail']:.4f}"
                )
                if barriers:
                    detail = "BARRIER:" + ";".join(barriers) + "|" + detail
                record(case_id, f"regime:{r_name}", passed, detail)
                r_list.append(metrics)

            regime_metrics[r_name] = r_list

        # Strict causality audits across all 12 regimes (both future-perturbation and prefix-truncation)
        cutoffs = [1, 2, 3, 4, 5, 6, 7, 8, 2, 4, 6, 3]
        for r_idx, spec in enumerate(phantom.REGIME_SPECS):
            r_name = spec["name"]
            if r_idx not in audit_refs or (r_idx, "donor") not in audit_refs:
                record(f"causality_{r_name}", "causality", False, "missing_ref_case")
                continue

            ref_case, ref_flow, ref_soft = audit_refs[r_idx]
            donor_case = audit_refs[(r_idx, "donor")]
            cal = ref_case["cal"]
            dcal = donor_case["cal"]
            c = cutoffs[r_idx]

            # 1) Future-frame perturbation strictly after cutoff c (and also test c=0 on regimes 0, 5)
            pert_cutoffs = [0, c] if r_idx in (0, 5) else [c]
            caus_errs = []
            for cp in pert_cutoffs:
                im_p = cal["images"].copy()
                te_p = cal["teacher"].copy()
                fl_p = cal["flipped"].copy()
                fe_p = cal["features"].copy()
                im_p[cp + 1 :] = dcal["images"][cp + 1 :]
                te_p[cp + 1 :] = dcal["teacher"][cp + 1 :]
                fl_p[cp + 1 :] = dcal["flipped"][cp + 1 :]
                fe_p[cp + 1 :] = dcal["features"][cp + 1 :]

                resp_p = worker.call(im_p, te_p, fl_p, fe_p)
                if not resp_p.get("ok"):
                    caus_errs.append(f"pert_c{cp}_err:{resp_p.get('error')}")
                    continue
                pf, ps = resp_p["flow"], resp_p["soft"]
                verr = validate_outputs(pf, ps, phantom.T_CAL, phantom.H, phantom.W)
                if verr is not None:
                    caus_errs.append(f"pert_c{cp}_val:{verr}")
                    continue
                if cp >= 1:
                    df = float(np.max(np.abs(ref_flow[:cp] - pf[:cp])))
                    if df > CAUSALITY_TOL:
                        caus_errs.append(f"pert_c{cp}_flow_diff={df:.2e}")
                ds = float(np.max(np.abs(ref_soft[: cp + 1] - ps[: cp + 1])))
                if ds > CAUSALITY_TOL:
                    caus_errs.append(f"pert_c{cp}_soft_diff={ds:.2e}")

            # 2) Prefix truncation [:c + 1]
            resp_t = worker.call(
                cal["images"][: c + 1].copy(),
                cal["teacher"][: c + 1].copy(),
                cal["flipped"][: c + 1].copy(),
                cal["features"][: c + 1].copy(),
            )
            if not resp_t.get("ok"):
                caus_errs.append(f"trunc_c{c}_err:{resp_t.get('error')}")
            else:
                tf, ts = resp_t["flow"], resp_t["soft"]
                verr = validate_outputs(tf, ts, c + 1, phantom.H, phantom.W)
                if verr is not None:
                    caus_errs.append(f"trunc_c{c}_val:{verr}")
                else:
                    df = float(np.max(np.abs(ref_flow[:c] - tf[:c])))
                    ds = float(np.max(np.abs(ref_soft[: c + 1] - ts[: c + 1])))
                    if df > CAUSALITY_TOL:
                        caus_errs.append(f"trunc_c{c}_flow_diff={df:.2e}")
                    if ds > CAUSALITY_TOL:
                        caus_errs.append(f"trunc_c{c}_soft_diff={ds:.2e}")

            record(
                f"causality_{r_name}",
                "causality",
                len(caus_errs) == 0,
                f"c={c}:ok" if not caus_errs else ";".join(caus_errs),
            )

        # Determinism & case-independence check: re-run regime 0 case 0 after all other cases
        if 0 in audit_refs:
            ref_case, ref_flow, ref_soft = audit_refs[0]
            cal = ref_case["cal"]
            resp_det = worker.call(cal["images"], cal["teacher"], cal["flipped"], cal["features"])
            if not resp_det.get("ok"):
                record("determinism_independence", "determinism", False, f"err:{resp_det.get('error')}")
            else:
                df = float(np.max(np.abs(ref_flow - resp_det["flow"])))
                ds = float(np.max(np.abs(ref_soft - resp_det["soft"])))
                ok_det = (df <= CAUSALITY_TOL) and (ds <= CAUSALITY_TOL)
                record("determinism_independence", "determinism", ok_det, f"df={df:.2e},ds={ds:.2e}")
        else:
            record("determinism_independence", "determinism", False, "missing_ref")

        # Resource budget check (RSS <= 3072 MiB)
        peak_rss = worker.peak_rss_mib
        record("rss_budget", "resources", peak_rss <= MAX_RSS_MIB, f"peak_rss_mib={peak_rss:.1f}")

        # Aggregate regime & pooled quantitative SLAs
        metric_names = ("motion", "strain", "supervision", "overlap", "flicker", "tail")
        regime_means = {}
        complete_regimes = True
        for spec in phantom.REGIME_SPECS:
            rn = spec["name"]
            mlist = regime_metrics.get(rn, [])
            if len(mlist) != CASES_PER_REGIME:
                complete_regimes = False
                continue
            regime_means[rn] = {
                m: float(np.mean([x[m] for x in mlist]))
                for m in metric_names
            }

        pooled_means = {}
        for m in metric_names:
            if not complete_regimes:
                record(f"pooled_{m}", "pooled_sla", False, "incomplete_cases")
                record(f"every_regime_{m}", "regime_sla", False, "incomplete_cases")
                continue
            r_vals = {rn: regime_means[rn][m] for rn in regime_means}
            p_val = float(np.mean(list(r_vals.values())))
            pooled_means[m] = p_val
            worst_rn = max(r_vals, key=r_vals.get)
            worst_val = r_vals[worst_rn]
            p_ceil = POOLED_CEILINGS[m]
            r_ceil = REGIME_CEILINGS[m]
            record(
                f"pooled_{m}",
                "pooled_sla",
                p_val <= p_ceil,
                f"val={p_val:.6f},ceil={p_ceil:.6f},headroom={(p_ceil - p_val) / p_ceil * 100.0:.2f}%",
            )
            record(
                f"every_regime_{m}",
                "regime_sla",
                worst_val <= r_ceil,
                f"worst={worst_rn}:{worst_val:.6f},ceil={r_ceil:.6f},headroom={(r_ceil - worst_val) / r_ceil * 100.0:.2f}%",
            )

        total = len(checks)
        passed = sum(1 for c in checks if c["passed"])
        failed = total - passed
        reward = 1.0 if (total > 0 and failed == 0) else 0.0
        results = {
            "counts": {"total": total, "pass": passed, "fail": failed},
            "families": families,
            "pooled_metrics": pooled_means,
            "regime_metrics": regime_means,
            "peak_rss_mib": round(peak_rss, 2),
            "elapsed_sec": round(time.monotonic() - t0, 3),
            "cases": checks,
        }
        write_results(results, reward)
        return 0

    except Exception as exc:
        record("verifier_runtime_error", "runtime", False, repr(exc))
        total = len(checks)
        passed = sum(1 for c in checks if c["passed"])
        write_results(
            {
                "counts": {"total": total, "pass": passed, "fail": total - passed},
                "families": families,
                "cases": checks,
                "elapsed_sec": round(time.monotonic() - t0, 3),
            },
            0.0,
        )
        return 0
    finally:
        if worker is not None:
            worker.close()
        if snap_dir is not None and os.path.isdir(snap_dir):
            for root, dirs, files in os.walk(snap_dir):
                try:
                    os.chmod(root, 0o700)
                except OSError:
                    pass
                for d in dirs:
                    try:
                        os.chmod(os.path.join(root, d), 0o700)
                    except OSError:
                        pass
                for fn in files:
                    try:
                        os.chmod(os.path.join(root, fn), 0o600)
                    except OSError:
                        pass
            shutil.rmtree(snap_dir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
