"""Blind independent verifier for streaming multiscale scalp EEG recovery."""

import copy
import hashlib
import json
import os
import pickle
import resource
import struct
import subprocess
import sys
import time
import traceback

import numpy as np

from ref_model import (
    EXPECTED_INIT_SHA256,
    EXPECTED_CHORDER_SHA256,
    EXPECTED_PREFIX_LEN,
    EXPECTED_PREFIX_SHA256,
    PREFIX_MARKER,
    PARENTS,
    ELEC_ANC,
    ZONE_CHANS,
    S2_CHANS,
    RefDecoder,
    compute_contribs,
    check_physical_output,
)
from workloads import (
    CEILINGS,
    REGIMES,
    RECORDINGS_PER_REGIME,
    generate_scored_recording,
    make_probe_frame,
    permute_frame,
    build_edge_probes,
    _make_book_kernels,
)

WORKSPACE = "/workspace"
LOG_DIR = "/logs/verifier"
MEM_LIMIT_KIB = 3_145_728  # 3 GiB
SCORED_SEED_BASE = 2026072100


def _read_exact(fd, n):
    chunks = []
    rem = n
    while rem > 0:
        b = os.read(fd, rem)
        if not b:
            raise EOFError("Worker IPC closed unexpectedly")
        chunks.append(b)
        rem -= len(b)
    return b"".join(chunks)


def _recv_msg(fd):
    hdr = _read_exact(fd, 8)
    (length,) = struct.unpack("!Q", hdr)
    return pickle.loads(_read_exact(fd, length))


def _send_msg(fd, obj):
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    hdr = struct.pack("!Q", len(payload))
    view = memoryview(hdr + payload)
    sent = 0
    total = len(view)
    while sent < total:
        n = os.write(fd, view[sent:])
        if n <= 0:
            raise BrokenPipeError("Worker IPC write failed")
        sent += n


class WorkerClient:
    """Manages an isolated receiver subprocess over dedicated IPC pipes."""

    def __init__(self, workspace=WORKSPACE):
        p2c_r, p2c_w = os.pipe()
        c2p_r, c2p_w = os.pipe()
        self._to_child = p2c_w
        self._from_child = c2p_r

        worker_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker.py")
        env = os.environ.copy()
        env.update({
            "OPENBLAS_NUM_THREADS": "2",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "TORCH_NUM_THREADS": "2",
            "PYTHONDONTWRITEBYTECODE": "1",
        })
        self.proc = subprocess.Popen(
            [
                sys.executable,
                worker_script,
                "--in-fd", str(p2c_r),
                "--out-fd", str(c2p_w),
                "--workspace", workspace,
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            pass_fds=(p2c_r, c2p_w),
            env=env,
        )
        os.close(p2c_r)
        os.close(c2p_w)

        tag, val = _recv_msg(self._from_child)
        if tag != "ready":
            self.close()
            raise RuntimeError(f"Worker startup failed ({tag}): {val}")

    def call(self, cmd, payload=None):
        _send_msg(self._to_child, (cmd, payload))
        tag, val = _recv_msg(self._from_child)
        if tag == "err":
            raise RuntimeError(val)
        return tag, val

    def init_inst(self, inst_id):
        tag, _ = self.call("init", inst_id)
        if tag != "ok":
            raise RuntimeError(f"Unexpected init reply: {tag}")

    def step(self, inst_id, frame):
        tag, val = self.call("step", (inst_id, frame))
        if tag != "res":
            raise RuntimeError(f"Unexpected step reply: {tag}")
        return val

    def del_inst(self, inst_id):
        self.call("del", inst_id)

    def probe_snapshot(self, frame0, frame1):
        tag, val = self.call("probe_snapshot", (frame0, frame1))
        if tag != "snapshot_res":
            raise RuntimeError(f"Unexpected snapshot reply: {tag}")
        return val

    def close(self):
        stdout_bytes = b""
        stderr_bytes = b""
        try:
            if self.proc.poll() is None:
                try:
                    _send_msg(self._to_child, ("quit", None))
                    _recv_msg(self._from_child)
                except Exception:
                    pass
        finally:
            for fd in (self._to_child, self._from_child):
                try:
                    os.close(fd)
                except OSError:
                    pass
            try:
                stdout_bytes, stderr_bytes = self.proc.communicate(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                stdout_bytes, stderr_bytes = self.proc.communicate()
        return stdout_bytes, stderr_bytes, self.proc.returncode


def snapshot_workspace_files(root=WORKSPACE):
    snap = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d != "__pycache__"]
        for fn in filenames:
            if fn.endswith(".pyc"):
                continue
            full = os.path.join(dirpath, fn)
            rel = os.path.relpath(full, root)
            st = os.stat(full)
            snap[rel] = (st.st_size, st.st_mtime_ns)
    return snap


def score_recording(frames, truth, preds, decoder):
    T = len(frames)
    book = frames[0]["book"]
    kernels = frames[0]["kernels"]
    contribs = compute_contribs(book, kernels)

    P_all = np.stack([p for p, _ in preds], axis=0)
    A_all = np.stack([a for _, a in preds], axis=0)
    D_all = decoder.decode(P_all, book, kernels)

    C_sub = (
        contribs[1][:, None, None, None, :]
        + contribs[2][None, :, None, None, :]
        + contribs[3][None, None, :, None, :]
        + contribs[4][None, None, None, :, :]
    ).reshape(625, 6)

    W_sum = 0.0
    A_sum = 0.0
    L_sum = 0.0
    L_cnt = 0
    I_sum = 0.0
    I_cnt = 0
    F_sum = 0.0
    F_cnt = 0
    O_sum = 0.0
    O_cnt = 0

    run_start = [None, None, None]

    for t in range(T):
        fr = frames[t]
        tr = truth[t]
        P = P_all[t]
        A = A_all[t]
        D = D_all[t]
        C = tr["C"]
        nodes = tr["nodes"]
        pres_set = set(tr["pres_idx"].tolist())
        M = len(pres_set)

        z_miss = [all(c not in pres_set for c in ZONE_CHANS[k]) for k in range(3)]

        E = D - C
        R = np.empty_like(E)
        for g_idx in range(12):
            chans = S2_CHANS[g_idx]
            R[chans] = E[chans] - E[chans].mean(axis=0, keepdims=True)
        for c in tr["pres_idx"]:
            L_sum += float(np.sum(R[c] ** 2)) / 2.0
            L_cnt += 1

        B = np.sqrt(C[:, 0::2] ** 2 + C[:, 1::2] ** 2)
        root_t = int(nodes[0])
        C_paths = C_sub + contribs[0, root_t][None, :]
        B_paths = np.sqrt(C_paths[:, 0::2] ** 2 + C_paths[:, 1::2] ** 2)

        lp = fr["local_p"]
        zp = fr["zone_p"]

        for k in range(3):
            if not z_miss[k]:
                for c in ZONE_CHANS[k]:
                    W_sum += float(np.sum((D[c] - C[c]) ** 2)) / 2.0
                    A_sum += float(np.sum((A[c] - B[c]) ** 2)) / 2.0
            else:
                z_prev = tr["prev_zones"][k]
                Q = zp[k, root_t, z_prev, :]
                for c in ZONE_CHANS[k]:
                    _, _v1, v2, v3, v4 = ELEC_ANC[c]
                    w = (
                        Q[:, None, None, None]
                        * lp[v2 - 4][:, :, None, None]
                        * lp[v3 - 4][None, :, :, None]
                        * lp[v4 - 4][None, None, :, :]
                    ).reshape(625)
                    w_err = np.sum((D[c][None, :] - C_paths) ** 2, axis=1) / 2.0
                    a_err = np.sum((A[c][None, :] - B_paths) ** 2, axis=1) / 2.0
                    W_sum += float(np.dot(w, w_err))
                    A_sum += float(np.dot(w, a_err))

        for v in range(4, 142):
            par_val = int(nodes[PARENTS[v]])
            usual = int(np.argmax(lp[v - 4, par_val, :]))
            tv = int(nodes[v])
            pv = P[v]
            brier = float(1.0 + np.dot(pv, pv) - 2.0 * pv[tv])
            if tv != usual:
                I_sum += brier
                I_cnt += 1
            else:
                F_sum += brier
                F_cnt += 1

        for k in range(3):
            if z_miss[k]:
                if run_start[k] is None:
                    run_start[k] = t
                t0 = run_start[k]
                z_start = 0 if t0 == 0 else int(truth[t0 - 1]["nodes"][1 + k])
                q = np.zeros(5, dtype=np.float64)
                q[z_start] = 1.0
                for tau in range(t0, t + 1):
                    if tau == t and M == 0:
                        pr = 0 if t == 0 else int(truth[t - 1]["nodes"][0])
                        wr = frames[t]["global_p"][pr, :]
                        mat = np.tensordot(wr, frames[t]["zone_p"][k], axes=([0], [0]))
                    else:
                        rt = int(truth[tau]["nodes"][0])
                        mat = frames[tau]["zone_p"][k, rt, :, :]
                    q = q @ mat
                pk = P[1 + k]
                O_sum += float(1.0 + np.dot(pk, pk) - 2.0 * np.dot(q, pk))
                O_cnt += 1
            else:
                run_start[k] = None

    return {
        "W": W_sum / (T * 90),
        "L": L_sum / max(L_cnt, 1),
        "A": A_sum / (T * 90),
        "I": I_sum / max(I_cnt, 1),
        "F": F_sum / max(F_cnt, 1),
        "O": O_sum / max(O_cnt, 1),
    }


def _sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def run_all():
    t_start = time.time()
    decoder = RefDecoder()
    cases = []
    families = {}

    def record(family, name, passed, detail="", metrics=None):
        entry = {
            "family": family,
            "name": name,
            "passed": bool(passed),
            "detail": detail,
        }
        if metrics is not None:
            entry["metrics"] = metrics
        cases.append(entry)
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0, "details": {}})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # ------------------------------------------------------------------
    # Family 1: Integrity & Anti-Bypass Checks
    # ------------------------------------------------------------------
    f1 = "F1_integrity_and_antibypass"
    init_path = os.path.join(WORKSPACE, "model", "__init__.py")
    chorder_path = os.path.join(WORKSPACE, "model", "standard_1020_chorder.py")
    quant_path = os.path.join(WORKSPACE, "model", "norm_ms_quantizer.py")

    if os.path.isfile(init_path) and _sha256_file(init_path) == EXPECTED_INIT_SHA256:
        record(f1, "immutable_model_init", True)
    else:
        record(f1, "immutable_model_init", False, "model/__init__.py missing or modified")

    if os.path.isfile(chorder_path) and _sha256_file(chorder_path) == EXPECTED_CHORDER_SHA256:
        record(f1, "immutable_standard_1020_chorder", True)
    else:
        record(f1, "immutable_standard_1020_chorder", False, "model/standard_1020_chorder.py missing or modified")

    prefix_ok = False
    prefix_msg = ""
    if os.path.isfile(quant_path):
        raw = open(quant_path, "rb").read()
        if len(raw) >= EXPECTED_PREFIX_LEN:
            prefix = raw[:EXPECTED_PREFIX_LEN]
            if prefix.endswith(PREFIX_MARKER) and hashlib.sha256(prefix).hexdigest() == EXPECTED_PREFIX_SHA256:
                prefix_ok = True
            else:
                prefix_msg = "Fixed prefix before '# Editable streaming encoder' was modified"
        else:
            prefix_msg = "norm_ms_quantizer.py shorter than fixed prefix"
    else:
        prefix_msg = "model/norm_ms_quantizer.py missing"
    record(f1, "immutable_fixed_prefix", prefix_ok, prefix_msg)

    ws_before = snapshot_workspace_files(WORKSPACE)

    # ------------------------------------------------------------------
    # Family 2: Interface, Snapshot, Determinism, Permutation, Response
    # ------------------------------------------------------------------
    f2 = "F2_interface_and_determinism"
    rng_p = np.random.default_rng(810001)
    book_p, kern_p = _make_book_kernels(rng_p, (10.0, 12.5), 6.0, [1.2, 1.1, 0.85, 0.35, 0.28])
    seq_a = [make_probe_frame(rng_p, book_p, kern_p, M=55) for _ in range(4)]
    seq_b = [make_probe_frame(rng_p, book_p, kern_p, M=50) for _ in range(4)]
    # Diverging suffix sharing prefix 0..1 with seq_a
    seq_c = [copy.deepcopy(seq_a[0]), copy.deepcopy(seq_a[1]),
             make_probe_frame(rng_p, book_p, kern_p, M=45),
             make_probe_frame(rng_p, book_p, kern_p, M=45)]

    worker_ok = True
    stdout_all_silent = True
    stdout_msgs = []
    ref_a_outputs = None

    try:
        w1 = WorkerClient(WORKSPACE)
        try:
            # 2a. Snapshot writability, aliasing, and mutation independence
            snap = w1.probe_snapshot(seq_a[0], seq_a[1])
            ok0, err0 = check_physical_output(snap["P0"], snap["A0"], seq_a[0]["book"], seq_a[0]["kernels"], decoder)
            ok1, err1 = check_physical_output(snap["P1"], snap["A1"], seq_a[1]["book"], seq_a[1]["kernels"], decoder)
            snap_ok = (
                ok0 and ok1
                and snap["alias_p"] == 0.0 and snap["alias_a"] == 0.0
                and snap["mut_p"] <= 1e-12 and snap["mut_a"] <= 1e-12
            )
            record(
                f2,
                "snapshot_and_mutation_independence",
                snap_ok,
                "" if snap_ok else f"ok0={ok0}({err0}) ok1={ok1}({err1}) alias=({snap['alias_p']:.2e},{snap['alias_a']:.2e}) mut=({snap['mut_p']:.2e},{snap['mut_a']:.2e})",
            )

            # 2b. Interleaved instances + repeat run + causal prefix invariance
            w1.init_inst("a1")
            w1.init_inst("b1")
            w1.init_inst("a2")
            w1.init_inst("c1")
            out_a1, out_a2, out_c1 = [], [], []
            for t in range(4):
                out_a1.append(w1.step("a1", seq_a[t]))
                _ = w1.step("b1", seq_b[t])
                out_a2.append(w1.step("a2", seq_a[t]))
                out_c1.append(w1.step("c1", seq_c[t]))
            w1.del_inst("a1")
            w1.del_inst("b1")
            w1.del_inst("a2")
            w1.del_inst("c1")

            # Repeat run in same process
            w1.init_inst("a3")
            out_a3 = [w1.step("a3", seq_a[t]) for t in range(4)]
            w1.del_inst("a3")

            ref_a_outputs = out_a1
            inter_p = max(float(np.max(np.abs(out_a1[t][0] - out_a2[t][0]))) for t in range(4))
            inter_a = max(float(np.max(np.abs(out_a1[t][1] - out_a2[t][1]))) for t in range(4))
            rep_p = max(float(np.max(np.abs(out_a1[t][0] - out_a3[t][0]))) for t in range(4))
            rep_a = max(float(np.max(np.abs(out_a1[t][1] - out_a3[t][1]))) for t in range(4))
            caus_p = max(float(np.max(np.abs(out_a1[t][0] - out_c1[t][0]))) for t in range(2))
            caus_a = max(float(np.max(np.abs(out_a1[t][1] - out_c1[t][1]))) for t in range(2))

            det_same_ok = max(inter_p, inter_a, rep_p, rep_a, caus_p, caus_a) <= 1e-12
            record(
                f2,
                "interleaved_repeat_causal_determinism",
                det_same_ok,
                f"inter=({inter_p:.2e},{inter_a:.2e}) rep=({rep_p:.2e},{rep_a:.2e}) causal=({caus_p:.2e},{caus_a:.2e})",
            )

            # 2c. Row-order permutation invariance across multi-packet stream
            w1.init_inst("perm")
            perm_p_max = 0.0
            perm_a_max = 0.0
            for t in range(4):
                M = len(seq_a[t]["names"])
                perm = rng_p.permutation(M)
                fr_perm = permute_frame(seq_a[t], perm)
                Pp, Ap = w1.step("perm", fr_perm)
                okp, errp = check_physical_output(Pp, Ap, fr_perm["book"], fr_perm["kernels"], decoder)
                if not okp:
                    raise RuntimeError(f"Physical check failed on permuted frame {t}: {errp}")
                perm_p_max = max(perm_p_max, float(np.max(np.abs(Pp - out_a1[t][0]))))
                perm_a_max = max(perm_a_max, float(np.max(np.abs(Ap - out_a1[t][1]))))
            w1.del_inst("perm")
            perm_ok = (perm_p_max <= 1e-7) and (perm_a_max <= 1e-6)
            record(
                f2,
                "row_order_permutation_invariance",
                perm_ok,
                f"max_dP={perm_p_max:.2e} (<=1e-7), max_dA={perm_a_max:.2e} (<=1e-6)",
            )

            # 2d. Input-response check (+2 * book[2] @ bank on every received lead on first packet)
            fr_base = copy.deepcopy(seq_a[0])
            fr_pert = copy.deepcopy(seq_a[0])
            delta_wave = (2.0 * fr_base["book"][2]) @ fr_base["bank"]
            fr_pert["eeg"] = fr_base["eeg"] + delta_wave[None, :]
            w1.init_inst("resp0")
            P_b, A_b = w1.step("resp0", fr_base)
            w1.del_inst("resp0")
            w1.init_inst("resp1")
            P_r, A_r = w1.step("resp1", fr_pert)
            w1.del_inst("resp1")
            ok_r, err_r = check_physical_output(P_r, A_r, fr_pert["book"], fr_pert["kernels"], decoder)
            dp_resp = float(np.max(np.abs(P_r - P_b)))
            da_resp = float(np.max(np.abs(A_r - A_b)))
            resp_ok = ok_r and (dp_resp > 1e-3) and (da_resp > 1e-2)
            record(
                f2,
                "input_response_check",
                resp_ok,
                f"ok={ok_r}({err_r}) max_dP={dp_resp:.4e} (>1e-3), max_dA={da_resp:.4e} (>1e-2)",
            )
        finally:
            out_b, err_b, rc = w1.close()
            if out_b:
                stdout_all_silent = False
                stdout_msgs.append(f"probe_worker1 stdout ({len(out_b)}B): {out_b[:120]!r}")
            if rc != 0:
                worker_ok = False

        # 2e. Fresh-process determinism check (<= 1e-12)
        w2 = WorkerClient(WORKSPACE)
        try:
            w2.init_inst("fresh")
            out_fresh = [w2.step("fresh", seq_a[t]) for t in range(4)]
            w2.del_inst("fresh")
            fp_max = max(float(np.max(np.abs(ref_a_outputs[t][0] - out_fresh[t][0]))) for t in range(4))
            fa_max = max(float(np.max(np.abs(ref_a_outputs[t][1] - out_fresh[t][1]))) for t in range(4))
            record(
                f2,
                "fresh_process_determinism",
                (fp_max <= 1e-12) and (fa_max <= 1e-12),
                f"max_dP={fp_max:.2e}, max_dA={fa_max:.2e} (<=1e-12)",
            )
        finally:
            out_b, err_b, rc = w2.close()
            if out_b:
                stdout_all_silent = False
                stdout_msgs.append(f"probe_worker2 stdout ({len(out_b)}B): {out_b[:120]!r}")
            if rc != 0:
                worker_ok = False
    except Exception as exc:
        worker_ok = False
        record(f2, "interface_probes_execution", False, f"{type(exc).__name__}: {exc}")

    # ------------------------------------------------------------------
    # Family 3: Adversarial Edge & Physical Probes
    # ------------------------------------------------------------------
    f3 = "F3_edge_and_physical_probes"
    edge_probes = build_edge_probes(seed=910001)
    if worker_ok:
        try:
            we = WorkerClient(WORKSPACE)
            try:
                for pname, pframes in edge_probes:
                    try:
                        we.init_inst(pname)
                        p_ok = True
                        p_err = ""
                        for t_idx, fr in enumerate(pframes):
                            P, A = we.step(pname, fr)
                            ok, err = check_physical_output(P, A, fr["book"], fr["kernels"], decoder)
                            if not ok:
                                p_ok = False
                                p_err = f"t={t_idx}: {err}"
                                break
                        we.del_inst(pname)
                        record(f3, pname, p_ok, p_err)
                    except Exception as exc:
                        record(f3, pname, False, f"{type(exc).__name__}: {exc}")
            finally:
                out_b, err_b, rc = we.close()
                if out_b:
                    stdout_all_silent = False
                    stdout_msgs.append(f"edge_worker stdout ({len(out_b)}B): {out_b[:120]!r}")
                if rc != 0:
                    worker_ok = False
        except Exception as exc:
            worker_ok = False
            record(f3, "edge_worker_startup", False, f"{type(exc).__name__}: {exc}")
    else:
        for pname, _ in edge_probes:
            record(f3, pname, False, "Skipped due to earlier worker failure")

    # ------------------------------------------------------------------
    # Families 4..7: 96-Recording Scored Suite (4 Regimes x 24 Recordings)
    # ------------------------------------------------------------------
    regime_families = {
        "Drift": "F4_regime_drift",
        "Reseating": "F5_regime_reseating",
        "Impulses": "F6_regime_impulses",
        "Combined": "F7_regime_combined_and_pooled",
    }
    regime_scores = {}
    scored_ok = True

    if worker_ok:
        try:
            ws = WorkerClient(WORKSPACE)
            try:
                for r_idx, regime in enumerate(REGIMES):
                    fam = regime_families[regime]
                    rec_losses = []
                    phys_ok = True
                    phys_err = ""
                    for j in range(RECORDINGS_PER_REGIME):
                        seed = SCORED_SEED_BASE + r_idx * 1000 + j
                        frames, truth, _hsp = generate_scored_recording(seed, regime)
                        inst_id = f"{regime}_{j}"
                        ws.init_inst(inst_id)
                        preds = []
                        for t_idx, fr in enumerate(frames):
                            P, A = ws.step(inst_id, fr)
                            ok, err = check_physical_output(P, A, fr["book"], fr["kernels"], decoder)
                            if not ok:
                                phys_ok = False
                                phys_err = f"{inst_id} t={t_idx}: {err}"
                                break
                            preds.append((P, A))
                        ws.del_inst(inst_id)
                        if not phys_ok:
                            break
                        rec_losses.append(score_recording(frames, truth, preds, decoder))

                    record(fam, f"{regime.lower()}_physical_checks", phys_ok, phys_err)
                    if not phys_ok:
                        scored_ok = False
                        for ax in ("W", "L", "A", "I", "F", "O"):
                            record(fam, f"{regime.lower()}_{ax}", False, "Skipped due to physical violation")
                        continue

                    mean_loss = {
                        ax: float(np.mean([rl[ax] for rl in rec_losses]))
                        for ax in ("W", "L", "A", "I", "F", "O")
                    }
                    regime_scores[regime] = mean_loss
                    families[fam]["details"] = {
                        "mean": mean_loss,
                        "ceiling": CEILINGS[regime],
                        "headroom_pct": {
                            ax: round((CEILINGS[regime][ax] - mean_loss[ax]) / CEILINGS[regime][ax] * 100.0, 2)
                            for ax in ("W", "L", "A", "I", "F", "O")
                        },
                    }
                    for ax in ("W", "L", "A", "I", "F", "O"):
                        val = mean_loss[ax]
                        ceil = CEILINGS[regime][ax]
                        hr = (ceil - val) / ceil * 100.0
                        record(
                            fam,
                            f"{regime.lower()}_{ax}",
                            val <= ceil,
                            f"val={val:.6f} <= ceil={ceil:.6f} (headroom={hr:.2f}%)",
                            metrics={"value": val, "ceiling": ceil, "headroom_pct": hr},
                        )
            finally:
                out_b, err_b, rc = ws.close()
                if out_b:
                    stdout_all_silent = False
                    stdout_msgs.append(f"scored_worker stdout ({len(out_b)}B): {out_b[:120]!r}")
                if rc != 0:
                    scored_ok = False
        except Exception as exc:
            scored_ok = False
            record("F7_regime_combined_and_pooled", "scored_suite_execution", False, f"{type(exc).__name__}: {exc}")
    else:
        scored_ok = False
        for regime in REGIMES:
            fam = regime_families[regime]
            record(fam, f"{regime.lower()}_skipped", False, "Skipped due to worker failure")

    # Pooled ceilings (Family 7)
    f7 = "F7_regime_combined_and_pooled"
    if scored_ok and len(regime_scores) == 4:
        pooled = {
            ax: float(np.mean([regime_scores[r][ax] for r in REGIMES]))
            for ax in ("W", "L", "A", "I", "F", "O")
        }
        families[f7].setdefault("details", {})["pooled"] = {
            "mean": pooled,
            "ceiling": CEILINGS["Pooled"],
            "headroom_pct": {
                ax: round((CEILINGS["Pooled"][ax] - pooled[ax]) / CEILINGS["Pooled"][ax] * 100.0, 2)
                for ax in ("W", "L", "A", "I", "F", "O")
            },
        }
        for ax in ("W", "L", "A", "I", "F", "O"):
            val = pooled[ax]
            ceil = CEILINGS["Pooled"][ax]
            hr = (ceil - val) / ceil * 100.0
            record(
                f7,
                f"pooled_{ax}",
                val <= ceil,
                f"val={val:.6f} <= ceil={ceil:.6f} (headroom={hr:.2f}%)",
                metrics={"value": val, "ceiling": ceil, "headroom_pct": hr},
            )
    else:
        for ax in ("W", "L", "A", "I", "F", "O"):
            record(f7, f"pooled_{ax}", False, "Incomplete regime results")

    # ------------------------------------------------------------------
    # Final anti-bypass, silent stdout, workspace immutability, RSS gate
    # ------------------------------------------------------------------
    record(f1, "silent_stdout", stdout_all_silent, "; ".join(stdout_msgs))

    ws_after = snapshot_workspace_files(WORKSPACE)
    ws_unchanged = (ws_before == ws_after)
    record(
        f1,
        "workspace_no_side_writes",
        ws_unchanged,
        "" if ws_unchanged else "Workspace files changed during evaluation",
    )

    rss_self = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    rss_child = int(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    rss_total = rss_self + rss_child
    record(
        f7,
        "memory_rss_gate",
        rss_total <= MEM_LIMIT_KIB,
        f"rss_self={rss_self} KiB + rss_child={rss_child} KiB = {rss_total} KiB <= {MEM_LIMIT_KIB} KiB",
        metrics={"rss_self_kib": rss_self, "rss_child_kib": rss_child, "rss_total_kib": rss_total},
    )

    elapsed = time.time() - t_start
    total = len(cases)
    passed = sum(1 for c in cases if c["passed"])
    failed = total - passed
    reward = 1.0 if (total > 0 and failed == 0) else 0.0

    results = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "reward": reward,
        "elapsed_sec": round(elapsed, 3),
        "rss_kib": {"self": rss_self, "child": rss_child, "total": rss_total, "limit": MEM_LIMIT_KIB},
        "families": families,
        "cases": cases,
    }

    os.makedirs(LOG_DIR, exist_ok=True)
    with open(os.path.join(LOG_DIR, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(LOG_DIR, "reward.txt"), "w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")

    print(f"VERIFIER SUMMARY: pass={passed}/{total} fail={failed} reward={reward:.1f} elapsed={elapsed:.2f}s rss={rss_total}KiB")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(run_all())
    except Exception as exc:
        os.makedirs(LOG_DIR, exist_ok=True)
        err_doc = {
            "counts": {"total": 1, "pass": 0, "fail": 1},
            "reward": 0.0,
            "families": {"fatal": {"total": 1, "pass": 0, "fail": 1}},
            "cases": [{"family": "fatal", "name": "verifier_exception", "passed": False, "detail": traceback.format_exc()}],
        }
        with open(os.path.join(LOG_DIR, "results.json"), "w", encoding="utf-8") as f:
            json.dump(err_doc, f, indent=2)
        with open(os.path.join(LOG_DIR, "reward.txt"), "w", encoding="utf-8") as f:
            f.write("0.0\n")
        sys.stderr.write(f"Verifier fatal error: {exc}\n")
        sys.exit(0)
