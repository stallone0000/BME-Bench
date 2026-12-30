"""Independent pristine replay worker evaluating smoke, 96 scored calls, and 3 repeats."""

from __future__ import annotations

import json
import math
import os
import pickle
import resource
import signal
import struct
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import torch

# Pristine modules are placed first on sys.path by driver.py
import layers as p_layers
import model as p_model

from regimes import (
    SMOKE_CAPACITY,
    SMOKE_DNA,
    SMOKE_INTERVALS,
    SMOKE_MASKS,
    SMOKE_SEED,
    ScanSpec,
    build_all_scans,
    interval_membership,
)


POOLED_LIMITS = {
    "state": 0.158,
    "response": 0.101,
    "occupancy": 0.045,
    "readout": 0.109,
    "cache": 0.131,
    "drift": 0.156,
}

WORST_LIMITS = {
    "state": 0.174,
    "response": 0.110,
    "occupancy": 0.049,
    "readout": 0.121,
    "cache": 0.141,
    "drift": 0.174,
}

CONSERVATION_TOL = 1e-6
REPEAT_BIAS_TOL = 1e-12
MAX_RSS_SUM_KIB = 3145728  # 3 GiB
CHILD_EXIT_LIMIT_SEC = 10.0
WORKER_TIME_LIMIT_SEC = 560.0


def _read_exact(fd: int, n: int) -> bytes:
    chunks = []
    rem = n
    while rem > 0:
        b = os.read(fd, rem)
        if not b:
            return b""
        chunks.append(b)
        rem -= len(b)
    return b"".join(chunks)


def _recv_msg(fd: int) -> Any:
    hdr = _read_exact(fd, 8)
    if not hdr:
        return None
    (length,) = struct.unpack("!Q", hdr)
    payload = _read_exact(fd, length)
    if len(payload) != length:
        return None
    return pickle.loads(payload)


def _send_msg(fd: int, obj: Any) -> None:
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    hdr = struct.pack("!Q", len(payload))
    data = hdr + payload
    mv = memoryview(data)
    sent = 0
    while sent < len(data):
        n = os.write(fd, mv[sent:])
        sent += n


def _tensor_to_wire(t: torch.Tensor) -> Tuple[bytes, Tuple[int, ...], str]:
    c = t.detach().contiguous()
    dtype_name = str(c.dtype).replace("torch.", "")
    raw = b"" if c.numel() == 0 else c.numpy().tobytes()
    return (raw, tuple(c.shape), dtype_name)


def _tensor_from_wire(wire: Tuple[bytes, Tuple[int, ...], str]) -> torch.Tensor:
    raw, shape, dtype_name = wire
    dtype = getattr(torch, dtype_name)
    if len(raw) == 0:
        return torch.empty(shape, dtype=dtype)
    return torch.frombuffer(bytearray(raw), dtype=dtype).reshape(shape).clone()


def _history_to_wire(h: Optional[p_model.History]) -> Optional[Dict[str, Any]]:
    if h is None:
        return None
    return {
        "ids": _tensor_to_wire(h.ids),
        "retired": _tensor_to_wire(h.retired),
        "tokens": _tensor_to_wire(h.tokens),
        "rows": _tensor_to_wire(h.rows),
        "error": _tensor_to_wire(h.error),
        "trace": _tensor_to_wire(h.trace),
        "bias": _tensor_to_wire(h.bias),
        "pinned": _tensor_to_wire(h.pinned),
        "busy": _tensor_to_wire(h.busy),
    }


def _rms(t: torch.Tensor) -> float:
    return float(torch.sqrt(torch.mean(t * t)).item())


def _check_interface(ids: torch.Tensor, bias: torch.Tensor, capacity: int, n_tok: int) -> Optional[str]:
    if ids.dtype != torch.int64:
        return f"ids dtype must be int64, got {ids.dtype}"
    if tuple(ids.shape) != (capacity,):
        return f"ids shape must be ({capacity},), got {tuple(ids.shape)}"
    if int(ids[0].item()) != 0:
        return f"ids[0] must be 0, got {int(ids[0].item())}"
    if int(ids[-1].item()) >= n_tok:
        return f"ids[-1] must be < N ({n_tok}), got {int(ids[-1].item())}"
    if capacity > 1 and not bool((ids[1:] > ids[:-1]).all().item()):
        return "ids must be strictly increasing with no duplicates"
    if bias.dtype != torch.float64:
        return f"bias dtype must be float64, got {bias.dtype}"
    if tuple(bias.shape) != (2, 3, capacity):
        return f"bias shape must be (2, 3, {capacity}), got {tuple(bias.shape)}"
    if not bool(torch.isfinite(bias).all().item()):
        return "bias contains non-finite values"
    if float(bias.min().item()) < -5.0 or float(bias.max().item()) > 5.0:
        return f"bias out of [-5, 5]: [{float(bias.min().item())}, {float(bias.max().item())}]"
    return None


def _check_commitments(
    ids: torch.Tensor,
    bias: torch.Tensor,
    tokens: torch.Tensor,
    epoch: int,
    history: Optional[p_model.History],
) -> Tuple[Optional[str], Dict[str, Any]]:
    ids_list = ids.tolist()
    if epoch == 0 or history is None:
        info: Dict[str, Any] = {"admissions": 0, "admitted_banks": set(), "evicted": set()}
    else:
        prev_set_all = set(history.ids.tolist())
        curr_set_all = set(ids_list)
        adm_all = curr_set_all - prev_set_all
        info = {
            "admissions": len(adm_all),
            "admitted_banks": {p % 5 for p in adm_all},
            "evicted": prev_set_all - curr_set_all,
        }

    # Bank balance: 6 per bank
    bank_counts = [0] * 5
    for p in ids_list:
        bank_counts[p % 5] += 1
    if any(c != 6 for c in bank_counts):
        return f"Bank counts must be [6,6,6,6,6], got {bank_counts}", info

    # Each masked view has >= 2 distinct banks containing a retained mask token
    for v in (1, 2, 3):
        mbanks = {p % 5 for p in ids_list if int(tokens[v, p].item()) == 2}
        if len(mbanks) < 2:
            return f"View {v} masked positions in cache span < 2 banks: {sorted(mbanks)}", info

    if epoch == 0:
        if history is not None:
            return "Internal error: epoch 0 must have history=None", info
        return None, info

    assert history is not None
    prev_ids_list = history.ids.tolist()
    prev_map = {p: r for r, p in enumerate(prev_ids_list)}
    prev_set = set(prev_ids_list)
    curr_set = set(ids_list)
    retired_set = set(history.retired.tolist())

    reentered = curr_set & retired_set
    if reentered:
        return f"Retired positions re-entered cache: {sorted(reentered)}", info

    admitted = curr_set - prev_set
    n_adm = len(admitted)
    if n_adm > 4:
        return f"Admissions {n_adm} exceed per-step limit 4", info
    if len(retired_set) + n_adm > 9:
        return f"Total scan admissions {len(retired_set) + n_adm} exceed scan limit 9", info

    admitted_banks = {p % 5 for p in admitted}
    if len(admitted_banks) != n_adm:
        return f"More than one admission in the same bank: admitted={sorted(admitted)}", info

    # Coefficient locks: retained position locked if history.pinned[r] or history.busy[p % 5]
    for j, p in enumerate(ids_list):
        if p in prev_map:
            r = prev_map[p]
            is_pinned = bool(history.pinned[r].item())
            is_busy = bool(history.busy[p % 5].item())
            if is_pinned or is_busy:
                if not torch.equal(bias[:, :, j], history.bias[:, :, r]):
                    max_d = float((bias[:, :, j] - history.bias[:, :, r]).abs().max().item())
                    return (
                        f"Locked coefficient changed at pos {p} (bank {p % 5}, pinned={is_pinned}, busy={is_busy}, max_diff={max_d:.3e})",
                        info,
                    )

    return None, info


def _replay_step(
    enc: p_model.Encoder,
    tokens: torch.Tensor,
    f_mat: torch.Tensor,
    ids: torch.Tensor,
    bias: torch.Tensor,
    epoch: int,
    history: Optional[p_model.History],
    commit_info: Dict[str, Any],
) -> Tuple[p_model.History, Dict[str, float]]:
    n_tok = tokens.shape[1]
    k_cap = ids.shape[0]

    with torch.no_grad():
        dense = enc(tokens)

        # Deployed block 0
        x0 = enc.table[tokens] + enc.pos[:n_tok]
        out1 = enc.layers[0](x0, index=ids, attention_weight_bias=bias[0])
        x_mid = out1["embeddings"]          # [4, N, 18]
        p1_dep = out1["attention_weights"]  # [4, 3, N, K]

        f_sel = f_mat[ids]  # [K, 4]
        m0_dep = torch.einsum("vhqk,kc->vhqc", p1_dep, f_sel)  # [4, 3, N, 4]
        c_dep = m0_dep.mean(dim=1)  # [4, N, 4]

        # Construct B [4, K, 18] and D_dep [4, K, 4]
        b_rows = torch.empty((4, k_cap, 18), dtype=torch.float64)
        d_dep = torch.empty((4, k_cap, 4), dtype=torch.float64)

        if history is None:
            b_rows.copy_(x_mid[:, ids])
            d_dep.copy_(c_dep[:, ids])
        else:
            prev_map = {int(p): r for r, p in enumerate(history.ids.tolist())}
            ids_list = ids.tolist()
            for j, pos in enumerate(ids_list):
                if pos in prev_map:
                    r = prev_map[pos]
                    for v in range(4):
                        if int(tokens[v, pos].item()) == int(history.tokens[v, pos].item()):
                            b_rows[v, j] = history.rows[v, r]
                            d_dep[v, j] = history.trace[v, r]
                        else:
                            b_rows[v, j] = x_mid[v, pos]
                            d_dep[v, j] = c_dep[v, pos]
                else:
                    b_rows[:, j] = x_mid[:, pos]
                    d_dep[:, j] = c_dep[:, pos]

        u_mat = p_layers.norm(b_rows)  # [4, K, 18]

        # Deployed block 1
        layer2 = enc.layers[1]
        out2 = layer2.sa_layer(p_layers.norm(x_mid), u_mat, u_mat, attention_weight_bias=bias[1])
        x2 = x_mid + out2["embeddings"]
        x2 = x2 + layer2.mlp(x2)
        p2_dep = out2["attention_weights"]  # [4, 3, N, K]

        head_out = enc.head(x2, tokens == 2)
        z_dep = head_out["embeddings"]  # [4, N, 18]
        y_dep = head_out["logits"]      # [36, 4104]

        # Dense interval masses & rollout
        p1_den = dense["attention_map_1"]
        p2_den = dense["attention_map_2"]
        m0_den = torch.einsum("vhqk,kc->vhqc", p1_den, f_mat)
        m1_den = torch.einsum("vhqk,kc->vhqc", p2_den, f_mat)
        c_den = m0_den.mean(dim=1)  # [4, N, 4]
        ev_den = 0.5 * (f_mat.unsqueeze(0) + c_den)  # [4, N, 4]
        q_den = torch.einsum("vhqk,vkc->vhqc", p2_den, ev_den)

        # Deployed interval masses & rollout
        m1_dep = torch.einsum("vhqk,kc->vhqc", p2_dep, f_sel)
        ev_dep = 0.5 * (f_sel.unsqueeze(0) + d_dep)  # [4, K, 4]
        q_dep = torch.einsum("vhqk,vkc->vhqc", p2_dep, ev_dep)

        e_err = z_dep - dense["embeddings"]
        l_err = y_dep - dense["logits"]
        a_err = torch.stack([m0_dep - m0_den, m1_dep - m1_den, q_dep - q_den], dim=0)

        # Conservation checks
        cons_intact = float(e_err[0].mean(dim=0).abs().max().item())
        cons_masked = float(e_err[1:4].mean(dim=(0, 1)).abs().max().item())
        cons_rollout = float(a_err[[0, 2]].mean(dim=(1, 3)).abs().max().item())

        # Fidelity metrics
        m_state = _rms(e_err)
        unmasked = tokens[1:4] != 2  # [3, N], includes class pos 0
        diff_resp = e_err[1:4] - e_err[0:1]
        m_response = _rms(diff_resp[unmasked])
        m_occupancy = _rms(a_err)
        m_readout = 0.5 * (_rms(l_err) + m_response)
        u_ref = p_layers.norm(dense["embeddings_1"][:, ids])
        m_cache = _rms(u_mat - u_ref)

        metrics: Dict[str, float] = {
            "finite": 1.0
            if (
                bool(torch.isfinite(e_err).all().item())
                and bool(torch.isfinite(l_err).all().item())
                and bool(torch.isfinite(a_err).all().item())
                and bool(torch.isfinite(u_mat).all().item())
            )
            else 0.0,
            "cons_intact": cons_intact,
            "cons_masked": cons_masked,
            "cons_rollout": cons_rollout,
            "cons_max": max(cons_intact, cons_masked, cons_rollout),
            "state": m_state,
            "response": m_response,
            "occupancy": m_occupancy,
            "readout": m_readout,
            "cache": m_cache,
        }

        if history is not None:
            both_unmasked = (tokens[1:4] != 2) & (history.tokens[1:4] != 2)
            diff_drift = e_err[1:4] - history.error[1:4]
            metrics["drift"] = _rms(diff_drift[both_unmasked])

        # Build next History
        if epoch == 0:
            next_retired = torch.empty((0,), dtype=torch.int64)
            next_pinned = torch.zeros((k_cap,), dtype=torch.bool)
            next_busy = torch.zeros((5,), dtype=torch.bool)
        else:
            assert history is not None
            prev_map = {int(p): r for r, p in enumerate(history.ids.tolist())}
            retired_sorted = sorted(set(history.retired.tolist()) | commit_info["evicted"])
            next_retired = torch.tensor(retired_sorted, dtype=torch.int64)
            next_pinned = torch.tensor(
                [
                    bool(history.pinned[prev_map[int(p)]].item()) if int(p) in prev_map else True
                    for p in ids.tolist()
                ],
                dtype=torch.bool,
            )
            next_busy = torch.tensor(
                [b in commit_info["admitted_banks"] for b in range(5)],
                dtype=torch.bool,
            )

        next_history = p_model.History(
            ids=ids.clone(),
            retired=next_retired,
            tokens=tokens.clone(),
            rows=b_rows.clone(),
            error=e_err.clone(),
            trace=d_dep.clone(),
            bias=bias.clone(),
            pinned=next_pinned,
            busy=next_busy,
        )
        return next_history, metrics


def run_worker(compiler_dir: str, child_cwd: str, compiler_worker_py: str, out_json: str) -> int:
    t0 = time.monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    req_r, req_w = os.pipe()
    resp_r, resp_w = os.pipe()

    child_tmp = os.path.join(os.path.dirname(out_json), "child_tmp")
    os.makedirs(child_tmp, exist_ok=True)
    child_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONPATH": compiler_dir,
        "PYTHONDONTWRITEBYTECODE": "1",
        "OPENBLAS_NUM_THREADS": "2",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "TORCH_NUM_THREADS": "1",
        "HOME": child_tmp,
        "TMPDIR": child_tmp,
    }

    child_stderr_path = os.path.join(os.path.dirname(out_json), "compiler_stderr.log")
    stderr_f = open(child_stderr_path, "wb")
    proc = subprocess.Popen(
        [sys.executable, "-I", compiler_worker_py, str(req_r), str(resp_w), child_cwd, compiler_dir],
        cwd=child_cwd,
        env=child_env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=stderr_f,
        pass_fds=(req_r, resp_w),
    )
    os.close(req_r)
    os.close(resp_w)

    report: Dict[str, Any] = {
        "fatal_error": None,
        "smoke": {"passed": False},
        "repeats": [],
        "runtime_violations": [],
        "commitment_failures": [],
        "conservation_failures": [],
        "call_records": [],
        "regime_metrics": {},
        "pooled_metrics": {},
        "worst_metrics": {},
        "timings": {},
        "rss": {},
    }

    def call_compiler(
        seed: int,
        dna: str,
        tokens: torch.Tensor,
        intervals: List[Tuple[int, int]],
        capacity: int,
        epoch: int,
        history: Optional[p_model.History],
        label: str,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[str]]:
        if time.monotonic() - t0 > WORKER_TIME_LIMIT_SEC:
            return None, None, f"Worker exceeded {WORKER_TIME_LIMIT_SEC}s time limit before {label}"
        req = {
            "seed": seed,
            "dna": dna,
            "tokens": _tensor_to_wire(tokens),
            "intervals": [list(pair) for pair in intervals],
            "capacity": capacity,
            "epoch": epoch,
            "history": _history_to_wire(history),
        }
        try:
            _send_msg(req_w, req)
            resp = _recv_msg(resp_r)
        except Exception as exc:
            return None, None, f"IPC failure on {label}: {type(exc).__name__}: {exc}"
        if resp is None:
            return None, None, f"Compiler child crashed/closed pipe on {label}"
        if not resp.get("ok"):
            if "violation" in resp:
                report["runtime_violations"].append({"call": label, "reason": resp["violation"]})
                return None, None, f"Runtime violation on {label}: {resp['violation']}"
            return None, None, f"Compiler error on {label}: {resp.get('error', 'unknown')}"
        return _tensor_from_wire(resp["ids"]), _tensor_from_wire(resp["bias"]), None

    try:
        # 1. Smoke panel
        smoke_panel = p_model.make_panel(
            SMOKE_SEED, SMOKE_DNA, SMOKE_MASKS, SMOKE_INTERVALS, SMOKE_CAPACITY
        )
        s_ids, s_bias, s_err = call_compiler(
            SMOKE_SEED,
            SMOKE_DNA,
            smoke_panel.tokens,
            SMOKE_INTERVALS,
            SMOKE_CAPACITY,
            0,
            None,
            "smoke",
        )
        if s_err is not None:
            report["smoke"] = {"passed": False, "error": s_err}
            report["fatal_error"] = s_err
            raise RuntimeError(s_err)

        iface_err = _check_interface(s_ids, s_bias, SMOKE_CAPACITY, smoke_panel.tokens.shape[1])
        if iface_err is not None:
            report["smoke"] = {"passed": False, "error": iface_err}
            report["fatal_error"] = iface_err
            raise RuntimeError(iface_err)

        with torch.no_grad():
            s_out = smoke_panel.model(smoke_panel.tokens, s_ids, s_bias)
            s_fin = bool(torch.isfinite(s_out["embeddings"]).all().item()) and bool(
                torch.isfinite(s_out["logits"]).all().item()
            )
        if not s_fin:
            report["smoke"] = {"passed": False, "error": "Smoke replay produced non-finite values"}
            report["fatal_error"] = "Smoke replay produced non-finite values"
            raise RuntimeError("Smoke replay non-finite")
        report["smoke"] = {"passed": True}

        # 2. 96 scored calls (6 regimes x 4 scans x 4 epochs) + 3 interleaved repeats
        scans = build_all_scans()
        saved_for_repeat: Dict[str, Dict[str, Any]] = {}
        # Trigger points: (regime_name, scan_idx, epoch) -> repeat_key to execute right after
        repeat_triggers = {
            ("regime_2_n_fragmented_boundaries", 0, 3): "repeat_1",
            ("regime_4_disjoint_churn_drift", 1, 3): "repeat_2",
            ("regime_6_gc_skew_high_compression", 3, 3): "repeat_3",
        }
        repeat_capture_targets = {
            ("regime_1_steady_turnover", 0, 0): "repeat_1",
            ("regime_3_bank_rotating_skew", 0, 2): "repeat_2",
            ("regime_5_hotspot_flip_reentry", 2, 3): "repeat_3",
        }

        per_regime_calls: Dict[str, List[Dict[str, float]]] = {}

        for spec in scans:
            enc = p_model.Encoder(spec.seed)
            f_mat = interval_membership(spec.dna, spec.intervals)
            intact_row = torch.tensor(spec.intact_tokens, dtype=torch.int64)
            history: Optional[p_model.History] = None
            per_regime_calls.setdefault(spec.regime, [])

            for epoch in range(4):
                label = f"{spec.regime}/scan{spec.scan_idx}/epoch{epoch}"
                tokens = intact_row.unsqueeze(0).repeat(4, 1)
                for v_idx, m_pos in enumerate(spec.epoch_masks[epoch], start=1):
                    tokens[v_idx, list(m_pos)] = 2

                # Capture snapshot BEFORE call if this call will be repeated later
                cap_key = repeat_capture_targets.get((spec.regime, spec.scan_idx, epoch))
                hist_before_clone = None
                if cap_key is not None and history is not None:
                    hist_before_clone = p_model.History(
                        ids=history.ids.clone(),
                        retired=history.retired.clone(),
                        tokens=history.tokens.clone(),
                        rows=history.rows.clone(),
                        error=history.error.clone(),
                        trace=history.trace.clone(),
                        bias=history.bias.clone(),
                        pinned=history.pinned.clone(),
                        busy=history.busy.clone(),
                    )

                c_t0 = time.monotonic()
                ids, bias, err = call_compiler(
                    spec.seed,
                    spec.dna,
                    tokens,
                    list(spec.intervals),
                    spec.capacity,
                    epoch,
                    history,
                    label,
                )
                c_dt = time.monotonic() - c_t0
                if err is not None:
                    report["fatal_error"] = err
                    raise RuntimeError(err)

                iface_err = _check_interface(ids, bias, spec.capacity, tokens.shape[1])
                if iface_err is not None:
                    report["commitment_failures"].append({"call": label, "reason": iface_err})
                    report["fatal_error"] = f"{label}: {iface_err}"
                    raise RuntimeError(report["fatal_error"])

                if cap_key is not None:
                    saved_for_repeat[cap_key] = {
                        "orig_label": label,
                        "seed": spec.seed,
                        "dna": spec.dna,
                        "tokens": tokens.clone(),
                        "intervals": list(spec.intervals),
                        "capacity": spec.capacity,
                        "epoch": epoch,
                        "history": hist_before_clone,
                        "orig_ids": ids.clone(),
                        "orig_bias": bias.clone(),
                    }

                commit_err, commit_info = _check_commitments(ids, bias, tokens, epoch, history)
                if commit_err is not None:
                    report["commitment_failures"].append({"call": label, "reason": commit_err})
                    # Still try to continue replay only if bank/interface ok?
                    # Contract: invalid outputs/commitments earn 0.0; compute metrics if replayable.
                    if "Bank counts" in commit_err or "Retired" in commit_err or "Admissions" in commit_err or "More than one" in commit_err:
                        # Fill safe fallback commit_info so next_history builds cleanly for diagnostics
                        prev_set = set(history.ids.tolist()) if history is not None else set()
                        curr_set = set(ids.tolist())
                        commit_info = {
                            "admissions": len(curr_set - prev_set),
                            "admitted_banks": {p % 5 for p in (curr_set - prev_set)},
                            "evicted": prev_set - curr_set,
                        }

                next_history, metrics = _replay_step(
                    enc, tokens, f_mat, ids, bias, epoch, history, commit_info
                )
                history = next_history

                if metrics["finite"] < 0.5:
                    report["fatal_error"] = f"Non-finite replay output on {label}"
                    raise RuntimeError(report["fatal_error"])

                if metrics["cons_max"] > CONSERVATION_TOL:
                    report["conservation_failures"].append(
                        {
                            "call": label,
                            "cons_intact": metrics["cons_intact"],
                            "cons_masked": metrics["cons_masked"],
                            "cons_rollout": metrics["cons_rollout"],
                        }
                    )

                rec = {
                    "call": label,
                    "regime": spec.regime,
                    "scan": spec.scan_idx,
                    "epoch": epoch,
                    "sec": round(c_dt, 4),
                    "admissions": commit_info.get("admissions", 0),
                    **metrics,
                }
                report["call_records"].append(rec)
                per_regime_calls[spec.regime].append(metrics)

                # Execute interleaved repeat if triggered here
                rep_key = repeat_triggers.get((spec.regime, spec.scan_idx, epoch))
                if rep_key is not None and rep_key in saved_for_repeat:
                    saved = saved_for_repeat[rep_key]
                    r_ids, r_bias, r_err = call_compiler(
                        saved["seed"],
                        saved["dna"],
                        saved["tokens"],
                        saved["intervals"],
                        saved["capacity"],
                        saved["epoch"],
                        saved["history"],
                        f"{rep_key}({saved['orig_label']})",
                    )
                    if r_err is not None:
                        report["repeats"].append(
                            {"repeat": rep_key, "orig_label": saved["orig_label"], "passed": False, "error": r_err}
                        )
                        report["fatal_error"] = r_err
                        raise RuntimeError(r_err)
                    ids_same = bool(torch.equal(r_ids, saved["orig_ids"]))
                    bias_diff = float((r_bias - saved["orig_bias"]).abs().max().item()) if r_bias.shape == saved["orig_bias"].shape else float("inf")
                    rep_ok = ids_same and (bias_diff <= REPEAT_BIAS_TOL)
                    report["repeats"].append(
                        {
                            "repeat": rep_key,
                            "orig_label": saved["orig_label"],
                            "passed": rep_ok,
                            "ids_identical": ids_same,
                            "max_abs_bias_diff": bias_diff,
                        }
                    )

        # Aggregate 6 regimes
        axes = ("state", "response", "occupancy", "readout", "cache", "drift")
        for r_name, m_list in per_regime_calls.items():
            rm: Dict[str, float] = {}
            for ax in axes:
                vals = [m[ax] for m in m_list if ax in m]
                rm[ax] = sum(vals) / len(vals)
            report["regime_metrics"][r_name] = rm

        for ax in axes:
            r_vals = [report["regime_metrics"][r][ax] for r in report["regime_metrics"]]
            report["pooled_metrics"][ax] = sum(r_vals) / len(r_vals)
            report["worst_metrics"][ax] = max(r_vals)

    except RuntimeError:
        pass
    finally:
        # Close request pipe and verify compiler child exits within 10 seconds
        try:
            os.close(req_w)
        except OSError:
            pass
        try:
            os.close(resp_r)
        except OSError:
            pass

        exit_t0 = time.monotonic()
        child_exited = False
        child_rc = None
        child_maxrss_kib = 0
        while time.monotonic() - exit_t0 <= CHILD_EXIT_LIMIT_SEC:
            pid, status, rusage = os.wait4(proc.pid, os.WNOHANG)
            if pid == proc.pid:
                child_exited = True
                child_rc = os.waitstatus_to_exitcode(status)
                child_maxrss_kib = int(rusage.ru_maxrss)
                break
            time.sleep(0.02)

        exit_elapsed = time.monotonic() - exit_t0
        if not child_exited:
            try:
                os.kill(proc.pid, signal.SIGKILL)
            except OSError:
                pass
            _, status, rusage = os.wait4(proc.pid, 0)
            child_rc = os.waitstatus_to_exitcode(status)
            child_maxrss_kib = int(rusage.ru_maxrss)

        stderr_f.close()
        worker_maxrss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        total_elapsed = time.monotonic() - t0

        report["timings"] = {
            "worker_sec": round(total_elapsed, 4),
            "worker_limit_sec": WORKER_TIME_LIMIT_SEC,
            "child_exit_sec": round(exit_elapsed, 4),
            "child_exit_limit_sec": CHILD_EXIT_LIMIT_SEC,
            "child_exited_cleanly": child_exited and (child_rc == 0),
            "child_returncode": child_rc,
        }
        report["rss"] = {
            "worker_maxrss_kib": worker_maxrss_kib,
            "child_maxrss_kib": child_maxrss_kib,
            "sum_maxrss_kib": worker_maxrss_kib + child_maxrss_kib,
            "limit_kib": MAX_RSS_SUM_KIB,
            "within_limit": (worker_maxrss_kib + child_maxrss_kib) < MAX_RSS_SUM_KIB,
        }

        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    return 0


if __name__ == "__main__":
    raise SystemExit(run_worker(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]))
