"""Master hidden verifier for streaming scalp EEG recovery."""
import hashlib
import json
import os
import pickle
import resource
import signal
import struct
import subprocess
import sys
import time
import numpy as np

from geometry import CEILINGS, validate_physical, score_recording
from generator import (
    REGIMES, RECS_PER_REGIME, generate_recording,
    permute_frame, make_input_response_pair, make_boundary_probes
)

WORKSPACE = "/workspace"
LOG_DIR = "/logs/verifier"
TESTS_DIR = os.path.dirname(os.path.abspath(__file__))

EXPECTED_INIT_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
EXPECTED_CHORDER_SHA256 = "f12c6b56b2542cc92a09af2d96807cc298ebbbb25ba764a33ff5be4267b2aca0"
EXPECTED_PREFIX_LEN = 4768
EXPECTED_PREFIX_SHA256 = "1b1b2edb4758f6fa8c5f1265f8592b446ac41a311a5db7dea5062a5b8283a838"

MAX_RSS_KIB = 3_145_728  # 3 GiB
MAX_WALL_SEC = 600.0


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _snapshot_workspace(root):
    snap = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        filenames.sort()
        for fn in filenames:
            full = os.path.join(dirpath, fn)
            rel = os.path.relpath(full, root)
            if os.path.islink(full):
                snap[rel] = ("link", os.readlink(full))
            else:
                st = os.stat(full)
                snap[rel] = ("file", st.st_size, _sha256_file(full))
    return snap


def _read_exact(fd, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = os.read(fd, n - len(buf))
        if not chunk:
            raise EOFError("worker pipe closed unexpectedly")
        buf.extend(chunk)
    return bytes(buf)


def _send_msg(fd, obj):
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    hdr = struct.pack("!Q", len(data))
    view = memoryview(hdr + data)
    sent = 0
    while sent < len(view):
        n = os.write(fd, view[sent:])
        if n <= 0:
            raise BrokenPipeError("worker pipe write failed")
        sent += n


def _recv_msg(fd):
    hdr = _read_exact(fd, 8)
    (length,) = struct.unpack("!Q", hdr)
    return pickle.loads(_read_exact(fd, length))


class WorkerClient:
    def __init__(self):
        self.cmd_r, self.cmd_w = os.pipe()
        self.res_r, self.res_w = os.pipe()
        env = os.environ.copy()
        env["OPENBLAS_NUM_THREADS"] = "2"
        env["OMP_NUM_THREADS"] = "2"
        env["MKL_NUM_THREADS"] = "2"
        env["TORCH_NUM_THREADS"] = "2"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        self.proc = subprocess.Popen(
            [sys.executable, os.path.join(TESTS_DIR, "worker.py"), str(self.cmd_r), str(self.res_w), WORKSPACE],
            pass_fds=(self.cmd_r, self.res_w),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        os.close(self.cmd_r)
        os.close(self.res_w)
        self.stdout_leaks = []

    def call(self, msg):
        _send_msg(self.cmd_w, msg)
        resp = _recv_msg(self.res_r)
        if resp.get("stdout"):
            self.stdout_leaks.append(resp["stdout"][:200])
        return resp

    def close(self):
        try:
            self.call({"cmd": "QUIT"})
        except Exception:
            pass
        for fd in (self.cmd_w, self.res_r):
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            out_b, _ = self.proc.communicate(timeout=10)
            if out_b:
                self.stdout_leaks.append(out_b.decode("utf-8", errors="replace")[:200])
        except Exception:
            self.proc.kill()
            self.proc.wait()


class Recorder:
    def __init__(self):
        self.cases = []
        self.families = {}

    def add(self, family, name, passed, detail="", metrics=None):
        entry = {
            "family": family,
            "name": name,
            "passed": bool(passed),
            "detail": str(detail),
        }
        if metrics is not None:
            entry["metrics"] = metrics
        self.cases.append(entry)
        fam = self.families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    def summary(self):
        total = len(self.cases)
        passed = sum(1 for c in self.cases if c["passed"])
        return {
            "counts": {"total": total, "pass": passed, "fail": total - passed},
            "families": self.families,
            "cases": self.cases,
        }


def run_recording_on_worker(worker, inst_id, frames, check_phys=True, save_snap=False, mutate_prev=False):
    resp = worker.call({"cmd": "NEW", "id": inst_id})
    if not resp["ok"]:
        return None, False, f"NEW failed: {resp.get('error', '')}"
    preds = []
    snap_all_ok = True
    for t, fr in enumerate(frames):
        r = worker.call({
            "cmd": "STEP",
            "id": inst_id,
            "frame": fr,
            "save_snapshot": save_snap,
            "mutate_prev": (mutate_prev and t > 0),
        })
        if not r["ok"]:
            worker.call({"cmd": "DEL", "id": inst_id})
            return None, False, f"STEP t={t} failed: {r.get('error', '')}"
        if not r.get("snap_ok", True):
            snap_all_ok = False
        P, A = r["P"], r["A"]
        if check_phys:
            ok_p, msg_p = validate_physical(P, A, fr["book"], fr["kernels"])
            if not ok_p:
                worker.call({"cmd": "DEL", "id": inst_id})
                return None, False, f"Physical violation at t={t}: {msg_p}"
        preds.append((P, A))
    worker.call({"cmd": "DEL", "id": inst_id})
    return preds, snap_all_ok, "ok"


def main():
    t_start = time.monotonic()
    os.makedirs(LOG_DIR, exist_ok=True)
    rec = Recorder()
    ws_before = _snapshot_workspace(WORKSPACE)

    # =========================================================================
    # F01: Static integrity, fixed prefix, nn.Module contract
    # =========================================================================
    init_path = os.path.join(WORKSPACE, "model", "__init__.py")
    chorder_path = os.path.join(WORKSPACE, "model", "standard_1020_chorder.py")
    quant_path = os.path.join(WORKSPACE, "model", "norm_ms_quantizer.py")

    init_ok = os.path.isfile(init_path) and _sha256_file(init_path) == EXPECTED_INIT_SHA256
    rec.add("F01_integrity_and_contract", "model_init_unchanged", init_ok,
            "ok" if init_ok else "model/__init__.py missing or modified")

    chorder_ok = os.path.isfile(chorder_path) and _sha256_file(chorder_path) == EXPECTED_CHORDER_SHA256
    rec.add("F01_integrity_and_contract", "chorder_unchanged", chorder_ok,
            "ok" if chorder_ok else "model/standard_1020_chorder.py missing or modified")

    prefix_ok = False
    prefix_detail = "model/norm_ms_quantizer.py missing"
    if os.path.isfile(quant_path):
        raw = open(quant_path, "rb").read()
        if len(raw) >= EXPECTED_PREFIX_LEN and hashlib.sha256(raw[:EXPECTED_PREFIX_LEN]).hexdigest() == EXPECTED_PREFIX_SHA256:
            prefix_ok = True
            prefix_detail = "ok"
        else:
            prefix_detail = "fixed prefix before editable marker modified"
    rec.add("F01_integrity_and_contract", "quantizer_fixed_prefix_unchanged", prefix_ok, prefix_detail)

    worker = WorkerClient()
    all_stdout_leaks = []
    loaded_ok = False
    try:
        r_load = worker.call({"cmd": "LOAD"})
        loaded_ok = bool(r_load["ok"] and r_load.get("is_nn_module", False))
        rec.add("F01_integrity_and_contract", "instantiable_nn_module", loaded_ok,
                "ok" if loaded_ok else r_load.get("error", "not a torch.nn.Module"))
    except Exception as exc:
        rec.add("F01_integrity_and_contract", "instantiable_nn_module", False, str(exc))

    if not loaded_ok:
        worker.close()
        _finalize(rec, t_start, all_stdout_leaks, ws_before)
        return

    # =========================================================================
    # F02: Snapshot immutability, mutation isolation, interleaving, cross-process determinism
    # =========================================================================
    det_frames_a, _ = generate_recording(88001, "Drift", T=4)
    det_frames_b, _ = generate_recording(88002, "Reseating", T=4)

    preds_a1, snap_ok, msg_a1 = run_recording_on_worker(worker, "a1", det_frames_a, check_phys=True, save_snap=True, mutate_prev=False)
    rec.add("F02_snapshot_mutation_and_determinism", "snapshot_unchanged_across_calls",
            preds_a1 is not None and snap_ok,
            "ok" if (preds_a1 is not None and snap_ok) else f"{msg_a1} snap_ok={snap_ok}")

    # Mutation isolation: mutate previous P, A and input buffers in-place
    preds_mut, _, msg_mut = run_recording_on_worker(worker, "a_mut", det_frames_a, check_phys=True, save_snap=True, mutate_prev=True)
    if preds_a1 is not None and preds_mut is not None:
        max_p_mut = max(float(np.max(np.abs(preds_a1[t][0] - preds_mut[t][0]))) for t in range(len(det_frames_a)))
        max_a_mut = max(float(np.max(np.abs(preds_a1[t][1] - preds_mut[t][1]))) for t in range(len(det_frames_a)))
        ok_mut = max_p_mut <= 1e-12 and max_a_mut <= 1e-12
        rec.add("F02_snapshot_mutation_and_determinism", "caller_mutation_isolation", ok_mut,
                f"max_dP={max_p_mut:.3e}, max_dA={max_a_mut:.3e}")
    else:
        rec.add("F02_snapshot_mutation_and_determinism", "caller_mutation_isolation", False, msg_mut)

    # Repeat run in same worker (verifies clean state reset between recordings)
    preds_a2, _, msg_a2 = run_recording_on_worker(worker, "a2", det_frames_a, check_phys=True)
    if preds_a1 is not None and preds_a2 is not None:
        max_p_rep = max(float(np.max(np.abs(preds_a1[t][0] - preds_a2[t][0]))) for t in range(len(det_frames_a)))
        max_a_rep = max(float(np.max(np.abs(preds_a1[t][1] - preds_a2[t][1]))) for t in range(len(det_frames_a)))
        ok_rep = max_p_rep <= 1e-12 and max_a_rep <= 1e-12
        rec.add("F02_snapshot_mutation_and_determinism", "repeat_run_and_reset_determinism", ok_rep,
                f"max_dP={max_p_rep:.3e}, max_dA={max_a_rep:.3e}")
    else:
        rec.add("F02_snapshot_mutation_and_determinism", "repeat_run_and_reset_determinism", False, msg_a2)

    # Interleaved dual instances
    ok_inter = False
    inter_detail = ""
    try:
        worker.call({"cmd": "NEW", "id": "il_a"})
        worker.call({"cmd": "NEW", "id": "il_b"})
        preds_il_a = []
        for t in range(len(det_frames_a)):
            ra = worker.call({"cmd": "STEP", "id": "il_a", "frame": det_frames_a[t]})
            rb = worker.call({"cmd": "STEP", "id": "il_b", "frame": det_frames_b[t]})
            if not (ra["ok"] and rb["ok"]):
                raise RuntimeError(ra.get("error", "") + rb.get("error", ""))
            preds_il_a.append((ra["P"], ra["A"]))
        worker.call({"cmd": "DEL", "id": "il_a"})
        worker.call({"cmd": "DEL", "id": "il_b"})
        if preds_a1 is not None:
            max_p_il = max(float(np.max(np.abs(preds_a1[t][0] - preds_il_a[t][0]))) for t in range(len(det_frames_a)))
            max_a_il = max(float(np.max(np.abs(preds_a1[t][1] - preds_il_a[t][1]))) for t in range(len(det_frames_a)))
            ok_inter = max_p_il <= 1e-12 and max_a_il <= 1e-12
            inter_detail = f"max_dP={max_p_il:.3e}, max_dA={max_a_il:.3e}"
    except Exception as exc:
        inter_detail = str(exc)
    rec.add("F02_snapshot_mutation_and_determinism", "interleaved_instances_isolation", ok_inter, inter_detail)

    # Fresh child process determinism
    worker2 = WorkerClient()
    ok_proc = False
    proc_detail = ""
    try:
        r2 = worker2.call({"cmd": "LOAD"})
        if not r2["ok"]:
            raise RuntimeError(r2.get("error", "LOAD failed"))
        preds_fresh, _, msg_f = run_recording_on_worker(worker2, "fresh_a", det_frames_a, check_phys=True)
        if preds_a1 is not None and preds_fresh is not None:
            max_p_fr = max(float(np.max(np.abs(preds_a1[t][0] - preds_fresh[t][0]))) for t in range(len(det_frames_a)))
            max_a_fr = max(float(np.max(np.abs(preds_a1[t][1] - preds_fresh[t][1]))) for t in range(len(det_frames_a)))
            ok_proc = max_p_fr <= 1e-12 and max_a_fr <= 1e-12
            proc_detail = f"max_dP={max_p_fr:.3e}, max_dA={max_a_fr:.3e}"
        else:
            proc_detail = msg_f
    except Exception as exc:
        proc_detail = str(exc)
    finally:
        worker2.close()
        all_stdout_leaks.extend(worker2.stdout_leaks)
    rec.add("F02_snapshot_mutation_and_determinism", "cross_process_determinism", ok_proc, proc_detail)

    # =========================================================================
    # F03: Permutation equivariance & Input-response anti-bypass probe
    # =========================================================================
    rng_perm = np.random.default_rng(88003)
    perm_frames = [permute_frame(fr, rng_perm) for fr in det_frames_a]
    preds_perm, _, msg_perm = run_recording_on_worker(worker, "perm_a", perm_frames, check_phys=True)
    if preds_a1 is not None and preds_perm is not None:
        max_p_eq = max(float(np.max(np.abs(preds_a1[t][0] - preds_perm[t][0]))) for t in range(len(det_frames_a)))
        max_a_eq = max(float(np.max(np.abs(preds_a1[t][1] - preds_perm[t][1]))) for t in range(len(det_frames_a)))
        ok_eq = max_p_eq <= 1e-7 and max_a_eq <= 1e-6
        rec.add("F03_equivariance_and_response", "channel_order_permutation_equivariance", ok_eq,
                f"max_dP={max_p_eq:.3e} (<=1e-7), max_dA={max_a_eq:.3e} (<=1e-6)")
    else:
        rec.add("F03_equivariance_and_response", "channel_order_permutation_equivariance", False, msg_perm)

    f_base, f_pert = make_input_response_pair(91001)
    p_base, _, msg_b = run_recording_on_worker(worker, "resp_base", [f_base], check_phys=True)
    p_pert, _, msg_p = run_recording_on_worker(worker, "resp_pert", [f_pert], check_phys=True)
    if p_base is not None and p_pert is not None:
        dP = float(np.max(np.abs(p_base[0][0] - p_pert[0][0])))
        dA = float(np.max(np.abs(p_base[0][1] - p_pert[0][1])))
        ok_resp = dP > 1e-3 and dA > 1e-2
        rec.add("F03_equivariance_and_response", "input_response_twice_book2", ok_resp,
                f"max_dP={dP:.4e} (>1e-3), max_dA={dA:.4e} (>1e-2)")
    else:
        rec.add("F03_equivariance_and_response", "input_response_twice_book2", False, f"{msg_b} | {msg_p}")

    # =========================================================================
    # F04: Edge-case & adversarial interface probes
    # =========================================================================
    for probe_name, seq in make_boundary_probes(92001):
        preds_pr, _, msg_pr = run_recording_on_worker(worker, f"probe_{probe_name}", seq, check_phys=True)
        rec.add("F04_boundary_and_adversarial_probes", probe_name, preds_pr is not None, msg_pr)

    # =========================================================================
    # F05..F08: 80 Independent 24-Packet Scored Recordings (4 Regimes x 20)
    # =========================================================================
    regime_families = {
        "Drift": "F05_regime_drift",
        "Reseating": "F06_regime_reseating",
        "Impulses": "F07_regime_impulses",
        "Combined": "F08_regime_combined",
    }
    regime_scores = {}
    base_seed = 20260400

    for reg_idx, regime in enumerate(REGIMES):
        fam = regime_families[regime]
        rec_metrics = []
        phys_ok_all = True
        phys_fail_msg = ""
        for k in range(RECS_PER_REGIME):
            rec_seed = base_seed + reg_idx * 1000 + k
            frames, truths = generate_recording(rec_seed, regime, T=24)
            preds, _, msg_r = run_recording_on_worker(worker, f"{regime}_{k}", frames, check_phys=True)
            if preds is None:
                phys_ok_all = False
                phys_fail_msg = f"rec {k}: {msg_r}"
                break
            sc = score_recording(frames, truths, preds)
            rec_metrics.append(sc)
            if (time.monotonic() - t_start) > MAX_WALL_SEC:
                phys_ok_all = False
                phys_fail_msg = f"wall clock exceeded {MAX_WALL_SEC}s during {regime} rec {k}"
                break

        rec.add(fam, f"{regime.lower()}_20_recordings_valid", phys_ok_all,
                "ok (20x24=480 packets)" if phys_ok_all else phys_fail_msg)

        if phys_ok_all and len(rec_metrics) == RECS_PER_REGIME:
            mean_m = {m: float(np.mean([r[m] for r in rec_metrics])) for m in ("W", "L", "A", "I", "F")}
            regime_scores[regime] = mean_m
            ceil = CEILINGS[regime]
            for m in ("W", "L", "A", "I", "F"):
                val = mean_m[m]
                lim = ceil[m]
                hr = (1.0 - val / lim) * 100.0
                rec.add(fam, f"{regime.lower()}_{m}", val <= lim,
                        f"{val:.6f} <= {lim:.4f} (headroom {hr:+.2f}%)",
                        metrics={"value": val, "ceiling": lim, "headroom_pct": hr})
        else:
            for m in ("W", "L", "A", "I", "F"):
                rec.add(fam, f"{regime.lower()}_{m}", False, "skipped due to recording failure")

    # =========================================================================
    # F09: Pooled SLA (equal-weight mean of the 4 regime means)
    # =========================================================================
    if len(regime_scores) == 4:
        pooled = {m: float(np.mean([regime_scores[reg][m] for reg in REGIMES])) for m in ("W", "L", "A", "I", "F")}
        ceil_p = CEILINGS["Pooled"]
        for m in ("W", "L", "A", "I", "F"):
            val = pooled[m]
            lim = ceil_p[m]
            hr = (1.0 - val / lim) * 100.0
            rec.add("F09_pooled_sla", f"pooled_{m}", val <= lim,
                    f"{val:.6f} <= {lim:.4f} (headroom {hr:+.2f}%)",
                    metrics={"value": val, "ceiling": lim, "headroom_pct": hr})
    else:
        for m in ("W", "L", "A", "I", "F"):
            rec.add("F09_pooled_sla", f"pooled_{m}", False, "incomplete regime results")

    worker.close()
    all_stdout_leaks.extend(worker.stdout_leaks)
    _finalize(rec, t_start, all_stdout_leaks, ws_before)


def _finalize(rec, t_start, stdout_leaks, ws_before):
    # Silent stdout check
    stdout_ok = len(stdout_leaks) == 0
    rec.add("F01_integrity_and_contract", "silent_stdout", stdout_ok,
            "ok" if stdout_ok else f"captured stdout: {stdout_leaks[0]!r}")

    # Workspace immutability check (no runtime writes)
    ws_after = _snapshot_workspace(WORKSPACE)
    ws_ok = (ws_before == ws_after)
    if ws_ok:
        ws_detail = "ok"
    else:
        added = sorted(set(ws_after) - set(ws_before))
        removed = sorted(set(ws_before) - set(ws_after))
        changed = sorted(k for k in (set(ws_before) & set(ws_after)) if ws_before[k] != ws_after[k])
        ws_detail = f"added={added[:5]}, removed={removed[:5]}, changed={changed[:5]}"
    rec.add("F01_integrity_and_contract", "workspace_no_runtime_writes", ws_ok, ws_detail)

    # F10: Resource & runtime budget
    self_rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    child_rss = int(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    tot_rss = self_rss + child_rss
    rss_ok = tot_rss <= MAX_RSS_KIB
    rec.add("F10_resource_and_runtime_budget", "peak_rss_under_3gib", rss_ok,
            f"self={self_rss} + max_child={child_rss} = {tot_rss} KiB <= {MAX_RSS_KIB} KiB",
            metrics={"self_rss_kib": self_rss, "child_rss_kib": child_rss, "total_rss_kib": tot_rss})

    elapsed = time.monotonic() - t_start
    time_ok = elapsed <= MAX_WALL_SEC
    rec.add("F10_resource_and_runtime_budget", "wall_time_under_600s", time_ok,
            f"{elapsed:.2f}s <= {MAX_WALL_SEC:.1f}s",
            metrics={"elapsed_sec": elapsed})

    summary = rec.summary()
    reward = 1.0 if summary["counts"]["fail"] == 0 and summary["counts"]["total"] > 0 else 0.0
    summary["reward"] = reward

    with open(os.path.join(LOG_DIR, "results.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(LOG_DIR, "reward.txt"), "w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")


if __name__ == "__main__":
    main()
