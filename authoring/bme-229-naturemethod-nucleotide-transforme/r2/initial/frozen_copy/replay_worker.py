"""Independent pristine replay worker for rolling DNA attention cache verification.

Loads pristine layers/model/tokenizers from an isolated directory, communicates with
compiler_child.py over binary pipes, owns all History state transitions, and enforces
every smoke, address, conservation, fidelity, repeatability, and resource contract rule.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import resource
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

POOLED_LIMITS = {
    "State": 0.158,
    "Response": 0.101,
    "Occupancy": 0.045,
    "Readout": 0.109,
    "Cache": 0.131,
    "Drift": 0.156,
}

WORST_LIMITS = {
    "State": 0.174,
    "Response": 0.11,
    "Occupancy": 0.049,
    "Readout": 0.121,
    "Cache": 0.141,
    "Drift": 0.174,
}

CONSERVATION_LIMIT = 1e-6
REPEAT_BIAS_LIMIT = 1e-12
RSS_SUM_LIMIT_KIB = 3145728  # 3 GiB in KiB
CHILD_EXIT_LIMIT_SEC = 10.0


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            return bytes(buf)
        buf.extend(chunk)
    return bytes(buf)


def _recv_msg(stream) -> Dict[str, Any]:
    hdr = _read_exact(stream, 8)
    if len(hdr) < 8:
        raise EOFError("Compiler child closed pipe unexpectedly")
    (length,) = struct.unpack("!Q", hdr)
    payload = _read_exact(stream, length)
    if len(payload) < length:
        raise EOFError("Truncated compiler child response")
    return pickle.loads(payload)


def _send_msg(stream, obj: Dict[str, Any]) -> None:
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    stream.write(struct.pack("!Q", len(payload)))
    stream.write(payload)
    stream.flush()


def _history_to_dict(history) -> Optional[Dict[str, Any]]:
    if history is None:
        return None
    return {
        "ids": history.ids.detach().cpu().numpy().copy(),
        "retired": history.retired.detach().cpu().numpy().copy(),
        "tokens": history.tokens.detach().cpu().numpy().copy(),
        "rows": history.rows.detach().cpu().numpy().copy(),
        **{key: getattr(history, key).numpy().copy() for key in ("trace","bias","pinned","busy")},
        "error": history.error.detach().cpu().numpy().copy(),
    }


def _replay_call(
    norm_fn,
    enc,
    tokens: torch.Tensor,
    ids: torch.Tensor,
    bias: torch.Tensor,
    history,
    ind: torch.Tensor,
    epoch: int,
) -> Dict[str, Any]:
    """Independent pristine replay following CONTRACT.md exactly."""
    n_tok = int(tokens.shape[1])
    k_cap = int(ids.shape[0])

    with torch.no_grad():
        dense = enc(tokens)

        x0 = enc.table[tokens] + enc.pos[:n_tok]
        out1 = enc.layers[0](x=x0, index=ids, attention_weight_bias=bias[0])
        X = out1["embeddings"]
        attn1 = out1["attention_weights"]

        # The interval evidence stored with each K/V row is path dependent.
        trace = (attn1.mean(1)[:, ids] @ ind[ids])
        if history is None:
            B = X[:, ids].clone()
        else:
            prev_pos_to_idx = {int(p): r for r, p in enumerate(history.ids.tolist())}
            B = torch.empty((4, k_cap, 18), dtype=torch.float64)
            ids_list = ids.tolist()
            for j, pos in enumerate(ids_list):
                r = prev_pos_to_idx.get(pos, -1)
                for v in range(4):
                    if r >= 0 and int(tokens[v, pos].item()) == int(history.tokens[v, pos].item()):
                        B[v, j] = history.rows[v, r]
                        trace[v, j] = history.trace[v, r]
                    else:
                        B[v, j] = X[v, pos]

        U = norm_fn(B)
        out2 = enc.layers[1].sa_layer(norm_fn(X), U, U, attention_weight_bias=bias[1])
        attn2 = out2["attention_weights"]
        x2 = X + out2["embeddings"]
        x2 = x2 + enc.layers[1].mlp(x2)
        head_out = enc.head(x2, tokens == 2)

        Z_dep = head_out["embeddings"]
        Y_dep = head_out["logits"]
        Z_den = dense["embeddings"]
        Y_den = dense["logits"]

        ind_sub = ind[ids]
        M_den = torch.stack(
            [
                torch.einsum("vhqk,kg->vhqg", dense["attention_map_1"], ind),
                torch.einsum("vhqk,kg->vhqg", dense["attention_map_2"], ind),
            ],
            dim=0,
        )
        M_dep = torch.stack(
            [
                torch.einsum("vhqk,kg->vhqg", attn1, ind_sub),
                torch.einsum("vhqk,kg->vhqg", attn2, ind_sub),
            ],
            dim=0,
        )

        target = dense["attention_map_2"] @ ((ind + M_den[0].mean(1))[:,None] * 0.5)
        rollout = attn2 @ ((ind_sub + trace)[:,None] * 0.5)
        finite = bool(
            torch.isfinite(Z_dep).all().item()
            and torch.isfinite(Y_dep).all().item()
            and torch.isfinite(M_dep).all().item()
            and torch.isfinite(U).all().item()
        )

        E = Z_dep - Z_den
        L = Y_dep - Y_den
        A = torch.cat((M_dep - M_den, (rollout - target).unsqueeze(0)))

        # Conservation scalars
        c_intact = float(E[0].mean(dim=0).abs().max().item())
        c_masked = float(E[1:4].mean(dim=(0, 1)).abs().max().item())
        c_occ = float(A[[0, 2]].mean(dim=(1, 3)).abs().max().item())

        # Fidelity metrics
        state = float(torch.sqrt((E ** 2).mean()).item())
        unmasked = tokens[1:4] != 2  # [3, N], includes class token at index 0
        response = float(torch.sqrt(((E[1:4] - E[0:1])[unmasked] ** 2).mean()).item())
        occupancy = float(torch.sqrt((A ** 2).mean()).item())
        logit_rms = float(torch.sqrt((L ** 2).mean()).item())
        readout = 0.5 * (logit_rms + response)
        u_den = norm_fn(dense["embeddings_1"][:, ids])
        cache = float(torch.sqrt(((U - u_den) ** 2).mean()).item())

        drift: Optional[float] = None
        if epoch >= 1 and history is not None:
            both_unmasked = (tokens[1:4] != 2) & (history.tokens[1:4] != 2)
            drift = float(torch.sqrt(((E[1:4] - history.error[1:4])[both_unmasked] ** 2).mean()).item())

        return {
            "finite": finite,
            "B": B,
            "trace": trace,
            "E": E,
            "conservation": {
                "intact_max": c_intact,
                "masked_max": c_masked,
                "occupancy_max": c_occ,
            },
            "metrics": {
                "State": state,
                "Response": response,
                "Occupancy": occupancy,
                "Readout": readout,
                "Cache": cache,
                "Drift": drift,
            },
        }


def _check_address_commitments(
    ids: torch.Tensor,
    tokens: torch.Tensor,
    history,
    epoch: int,
    total_admissions_so_far: int,
) -> Tuple[List[str], int, List[int]]:
    errs: List[str] = []
    ids_list = ids.tolist()
    ids_set = set(ids_list)

    # 5 banks, exact 6 each
    bank_counts = [0] * 5
    for p in ids_list:
        bank_counts[p % 5] += 1
    if any(c != 6 for c in bank_counts):
        errs.append(f"Bank balance violated: counts={bank_counts} (expected [6,6,6,6,6])")

    # Each masked view v in {1,2,3} has retained mask tokens in >= 2 distinct banks
    for v in (1, 2, 3):
        mask_banks = {p % 5 for p in ids_list if int(tokens[v, p].item()) == 2}
        if len(mask_banks) < 2:
            errs.append(f"View {v} retained masks span {len(mask_banks)} bank(s) (< 2)")

    admissions = 0
    retired_next: List[int] = []
    if epoch >= 1:
        assert history is not None
        prev_ids_set = set(history.ids.tolist())
        prev_retired_set = set(history.retired.tolist())
        reentered = sorted(ids_set & prev_retired_set)
        if reentered:
            errs.append(f"Retired positions re-entered cache: {reentered[:6]}")
        admissions = len(ids_set - prev_ids_set)
        if admissions > 4:
            errs.append(f"Per-transition admissions={admissions} > 4")
        if total_admissions_so_far + admissions > 9:
            errs.append(f"Cumulative scan admissions={total_admissions_so_far + admissions} > 9")
        evicted = prev_ids_set - ids_set
        retired_next = sorted(prev_retired_set | evicted)

    return errs, admissions, retired_next


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pristine-dir", required=True)
    parser.add_argument("--cand-dir", required=True)
    parser.add_argument("--child-cwd", required=True)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    t_start = time.perf_counter()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    # Import pristine modules ONLY from pristine_dir
    sys.path.insert(0, args.pristine_dir)
    import layers as p_layers
    import model as p_model
    import tokenizers as p_tok

    tests_dir = str(Path(__file__).resolve().parent)
    sys.path.insert(1, tests_dir)
    import hidden_regimes as hr

    tokenizer = p_tok.KmersTokenizer()
    scans = hr.build_all_scans(tokenizer)

    child_env = os.environ.copy()
    child_env["PYTHONPATH"] = args.cand_dir
    child_env["CAND_DIR"] = args.cand_dir
    child_env["OPENBLAS_NUM_THREADS"] = "1"
    child_env["OMP_NUM_THREADS"] = "1"
    child_env["MKL_NUM_THREADS"] = "1"
    child_env["TORCH_NUM_THREADS"] = "1"
    child_env["PYTHONDONTWRITEBYTECODE"] = "1"

    child_script = str(Path(__file__).resolve().parent / "compiler_child.py")
    proc = subprocess.Popen(
        [sys.executable, "-u", child_script],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=args.child_cwd,
        env=child_env,
    )

    report: Dict[str, Any] = {
        "startup": {"ok": False, "error": None},
        "smoke": {"ok": False, "error": None},
        "address": {"total": 0, "passed": 0, "failures": []},
        "conservation": {
            "total": 0,
            "passed": 0,
            "max_intact": 0.0,
            "max_masked": 0.0,
            "max_occupancy": 0.0,
            "failures": [],
        },
        "diagnostics": [],
        "regimes": {},
        "pooled": {},
        "worst": {},
        "fidelity_ok": False,
        "repeatability": {"probes": [], "ok": False},
        "resource": {},
        "child_stderr_tail": "",
        "elapsed_sec": 0.0,
    }

    try:
        ready = _recv_msg(proc.stdout)
        if not ready.get("ok"):
            report["startup"]["error"] = ready.get("error", "Unknown startup error")
            raise RuntimeError(report["startup"]["error"])
        report["startup"]["ok"] = True

        # 1. Exact smoke panel from smoke.py
        smoke_dna = "ACCGTANATGCCGTATATTG" * 4
        smoke_masks = [[1], [3], [4]]
        smoke_intervals = [(1, 5), (22, 27), (40, 44), (66, 72)]
        smoke_p = p_model.make_panel(1, smoke_dna, smoke_masks, smoke_intervals, 6)
        _, _, smoke_spans = hr.tokenize_with_spans(tokenizer, smoke_dna)
        smoke_ind = hr.interval_indicator(smoke_spans, smoke_intervals)

        _send_msg(
            proc.stdin,
            {
                "seed": 1,
                "dna": smoke_dna,
                "tokens": smoke_p.tokens.numpy(),
                "intervals": smoke_intervals,
                "capacity": 6,
                "epoch": 0,
                "history": None,
            },
        )
        smoke_resp = _recv_msg(proc.stdout)
        if not smoke_resp.get("ok"):
            report["smoke"]["error"] = smoke_resp.get("error", "Smoke call failed")
        else:
            s_ids = torch.tensor(smoke_resp["ids"], dtype=torch.int64)
            s_bias = torch.tensor(smoke_resp["bias"], dtype=torch.float64)
            s_rep = _replay_call(p_layers.norm, smoke_p.model, smoke_p.tokens, s_ids, s_bias, None, smoke_ind, 0)
            if not s_rep["finite"]:
                report["smoke"]["error"] = "Pristine replay produced non-finite tensors on smoke panel"
            else:
                report["smoke"]["ok"] = True

        # 2. Run all 6 regimes x 4 scans x 4 epochs + interleaved repeatability probes
        # Save 3 repeatability targets:
        #   - ("R1_sliding_locus", 0, 0) -> re-tested after R2 finishes
        #   - ("R3_bank_skew_overlap", 1, 2) -> re-tested after R5 finishes
        #   - ("R5_oscillating_staleness", 2, 3) -> re-tested after R6 finishes
        probe_targets = {
            ("R1_sliding_locus", 0, 0): "R2_hotspot_jump",
            ("R3_bank_skew_overlap", 1, 2): "R5_oscillating_staleness",
            ("R5_oscillating_staleness", 2, 3): "R6_asymmetric_narrow_intervals",
        }
        saved_probes: Dict[Tuple[str, int, int], Dict[str, Any]] = {}

        regime_axes: Dict[str, Dict[str, List[float]]] = {
            r: {ax: [] for ax in POOLED_LIMITS} for r in hr.REGIME_NAMES
        }
        regime_call_ok: Dict[str, int] = {r: 0 for r in hr.REGIME_NAMES}
        regime_call_total: Dict[str, int] = {r: 0 for r in hr.REGIME_NAMES}

        # Group scans by regime in order
        by_regime: Dict[str, List[Any]] = {r: [] for r in hr.REGIME_NAMES}
        for s in scans:
            by_regime[s.regime].append(s)

        abort_remaining = False
        for rname in hr.REGIME_NAMES:
            for spec in by_regime[rname]:
                _, ids0, spans = hr.tokenize_with_spans(tokenizer, spec.dna)
                ind = hr.interval_indicator(spans, spec.intervals)
                enc = p_model.Encoder(spec.seed)
                history = None
                total_adm = 0
                scan_broken = False

                for ep in range(4):
                    regime_call_total[rname] += 1
                    report["address"]["total"] += 1
                    report["conservation"]["total"] += 1

                    if abort_remaining or scan_broken:
                        if len(report["address"]["failures"]) < 20:
                            report["address"]["failures"].append(
                                f"{rname}/scan{spec.scan_idx}/ep{ep}: skipped due to prior failure"
                            )
                        continue

                    tokens = torch.tensor([ids0] * 4, dtype=torch.int64)
                    for v_idx, mask_pos in enumerate(spec.epoch_masks[ep], 1):
                        tokens[v_idx, mask_pos] = 2

                    req_payload = {
                        "seed": spec.seed,
                        "dna": spec.dna,
                        "tokens": tokens.numpy().copy(),
                        "intervals": list(spec.intervals),
                        "capacity": spec.capacity,
                        "epoch": ep,
                        "history": _history_to_dict(history),
                    }
                    _send_msg(proc.stdin, req_payload)
                    resp = _recv_msg(proc.stdout)
                    if not resp.get("ok"):
                        err_msg = resp.get("error", "Compiler call failed")
                        if len(report["address"]["failures"]) < 20:
                            report["address"]["failures"].append(
                                f"{rname}/scan{spec.scan_idx}/ep{ep}: {err_msg}"
                            )
                        scan_broken = True
                        if "NotImplementedError" in err_msg:
                            abort_remaining = True
                        continue

                    ids_np = resp["ids"]
                    bias_np = resp["bias"]
                    ids_t = torch.tensor(ids_np, dtype=torch.int64)
                    bias_t = torch.tensor(bias_np, dtype=torch.float64)

                    key = (rname, spec.scan_idx, ep)
                    if key in probe_targets:
                        saved_probes[key] = {
                            "req": req_payload,
                            "ids": ids_np.copy(),
                            "bias": bias_np.copy(),
                        }

                    addr_errs, adm, retired_next = _check_address_commitments(
                        ids_t, tokens, history, ep, total_adm
                    )
                    busy = torch.zeros(5, dtype=torch.bool)
                    pinned = torch.zeros(len(ids_t), dtype=torch.bool)
                    locked = permanent_only = 0
                    if history is not None:
                        prev = {p:j for j,p in enumerate(history.ids.tolist())}
                        for j, pos in enumerate(ids_t.tolist()):
                            bank = pos % 5
                            if pos not in prev:
                                if busy[bank]:
                                    addr_errs.append(f"Multiple admissions to bank {bank}")
                                busy[bank] = True
                                pinned[j] = True
                            else:
                                old = prev[pos]
                                pinned[j] = history.pinned[old]
                                if pinned[j] or history.busy[bank]:
                                    locked += 1
                                    permanent_only += int(not history.busy[bank])
                                    if not torch.equal(bias_t[:,:,j], history.bias[:,:,old]):
                                        addr_errs.append(f"Locked coefficients changed at {pos}")
                    if addr_errs:
                        if len(report["address"]["failures"]) < 20:
                            report["address"]["failures"].append(
                                f"{rname}/scan{spec.scan_idx}/ep{ep}: " + "; ".join(addr_errs)
                            )
                    else:
                        report["address"]["passed"] += 1
                    total_adm += adm

                    rep = _replay_call(p_layers.norm, enc, tokens, ids_t, bias_t, history, ind, ep)
                    if not rep["finite"]:
                        if len(report["conservation"]["failures"]) < 20:
                            report["conservation"]["failures"].append(
                                f"{rname}/scan{spec.scan_idx}/ep{ep}: non-finite replay"
                            )
                        scan_broken = True
                        continue

                    cons = rep["conservation"]
                    report["conservation"]["max_intact"] = max(
                        report["conservation"]["max_intact"], cons["intact_max"]
                    )
                    report["conservation"]["max_masked"] = max(
                        report["conservation"]["max_masked"], cons["masked_max"]
                    )
                    report["conservation"]["max_occupancy"] = max(
                        report["conservation"]["max_occupancy"], cons["occupancy_max"]
                    )
                    if (
                        cons["intact_max"] <= CONSERVATION_LIMIT
                        and cons["masked_max"] <= CONSERVATION_LIMIT
                        and cons["occupancy_max"] <= CONSERVATION_LIMIT
                    ):
                        report["conservation"]["passed"] += 1
                    else:
                        if len(report["conservation"]["failures"]) < 20:
                            report["conservation"]["failures"].append(
                                f"{rname}/scan{spec.scan_idx}/ep{ep}: "
                                f"intact={cons['intact_max']:.3e}, "
                                f"masked={cons['masked_max']:.3e}, "
                                f"occ={cons['occupancy_max']:.3e}"
                            )

                    report["diagnostics"].append(dict(regime=rname,scan=spec.scan_idx,epoch=ep,
                        admissions=adm,pinned=int(pinned.sum()),busy=int(busy.sum()),
                        locked=locked,permanent_only=permanent_only,axes=rep["metrics"],
                        address_errors=addr_errs,conservation=cons))
                    metrics = rep["metrics"]
                    for ax, val in metrics.items():
                        if val is not None:
                            regime_axes[rname][ax].append(val)
                    regime_call_ok[rname] += 1

                    # Advance history owned by evaluator
                    history = p_model.History(
                        ids=ids_t.clone(),
                        retired=torch.tensor(retired_next, dtype=torch.int64),
                        tokens=tokens.clone(),
                        rows=rep["B"].clone(),
                        trace=rep["trace"].clone(), bias=bias_t.clone(),
                        pinned=pinned, busy=busy,
                        error=rep["E"].clone(),
                    )

            # Execute any repeatability probes scheduled right after this regime
            if not abort_remaining:
                for pkey, trigger_regime in probe_targets.items():
                    if trigger_regime == rname and pkey in saved_probes:
                        saved = saved_probes[pkey]
                        _send_msg(proc.stdin, saved["req"])
                        rep_resp = _recv_msg(proc.stdout)
                        probe_label = f"{pkey[0]}/scan{pkey[1]}/ep{pkey[2]}_after_{rname}"
                        if not rep_resp.get("ok"):
                            report["repeatability"]["probes"].append(
                                {
                                    "name": probe_label,
                                    "ok": False,
                                    "error": rep_resp.get("error", "Repeat call failed"),
                                }
                            )
                        else:
                            ids_match = bool(np.array_equal(rep_resp["ids"], saved["ids"]))
                            bias_diff = float(np.max(np.abs(rep_resp["bias"] - saved["bias"])))
                            ok = ids_match and (bias_diff <= REPEAT_BIAS_LIMIT)
                            report["repeatability"]["probes"].append(
                                {
                                    "name": probe_label,
                                    "ok": ok,
                                    "ids_identical": ids_match,
                                    "max_bias_diff": bias_diff,
                                }
                            )

        # Aggregate regime, pooled, worst fidelity metrics
        all_complete = True
        for rname in hr.REGIME_NAMES:
            r_dict: Dict[str, Any] = {
                "calls_completed": regime_call_ok[rname],
                "calls_expected": regime_call_total[rname],
                "means": {},
            }
            for ax in POOLED_LIMITS:
                vals = regime_axes[rname][ax]
                expected_n = 12 if ax == "Drift" else 16
                if len(vals) == expected_n:
                    r_dict["means"][ax] = float(sum(vals) / len(vals))
                else:
                    r_dict["means"][ax] = None
                    all_complete = False
            report["regimes"][rname] = r_dict

        if all_complete:
            fid_ok = True
            for ax in POOLED_LIMITS:
                r_means = [report["regimes"][r]["means"][ax] for r in hr.REGIME_NAMES]
                pooled_v = float(sum(r_means) / len(r_means))
                worst_v = float(max(r_means))
                report["pooled"][ax] = pooled_v
                report["worst"][ax] = worst_v
                if pooled_v > POOLED_LIMITS[ax] or worst_v > WORST_LIMITS[ax]:
                    fid_ok = False
            report["fidelity_ok"] = fid_ok
        else:
            report["fidelity_ok"] = False

        report["repeatability"]["ok"] = (
            len(report["repeatability"]["probes"]) == len(probe_targets)
            and all(p["ok"] for p in report["repeatability"]["probes"])
        )

    except Exception as exc:
        report["worker_exception"] = f"{type(exc).__name__}: {exc}"

    # Close child stdin and enforce 10s clean exit + capture child max RSS via wait4
    t_close = time.perf_counter()
    try:
        if proc.stdin and not proc.stdin.closed:
            proc.stdin.close()
    except Exception:
        pass

    child_rc = None
    child_rss_kib = 0
    child_exit_sec = None
    deadline = t_close + CHILD_EXIT_LIMIT_SEC
    while time.perf_counter() < deadline:
        pid, status, rusage = os.wait4(proc.pid, os.WNOHANG)
        if pid != 0:
            child_exit_sec = time.perf_counter() - t_close
            child_rss_kib = int(rusage.ru_maxrss)
            if os.WIFEXITED(status):
                child_rc = os.WEXITSTATUS(status)
            else:
                child_rc = -os.WTERMSIG(status)
            break
        time.sleep(0.02)

    if child_rc is None:
        proc.kill()
        _, status, rusage = os.wait4(proc.pid, 0)
        child_exit_sec = time.perf_counter() - t_close
        child_rss_kib = int(rusage.ru_maxrss)
        child_rc = -9

    try:
        stderr_data = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        report["child_stderr_tail"] = stderr_data[-2000:]
    except Exception:
        pass

    worker_rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    sum_rss_kib = worker_rss_kib + child_rss_kib
    elapsed = time.perf_counter() - t_start
    report["elapsed_sec"] = elapsed
    report["resource"] = {
        "worker_max_rss_kib": worker_rss_kib,
        "child_max_rss_kib": child_rss_kib,
        "sum_max_rss_kib": sum_rss_kib,
        "rss_limit_kib": RSS_SUM_LIMIT_KIB,
        "rss_ok": sum_rss_kib < RSS_SUM_LIMIT_KIB,
        "child_exit_code": child_rc,
        "child_exit_sec": child_exit_sec,
        "child_exit_ok": (child_rc == 0) and (child_exit_sec is not None) and (child_exit_sec <= CHILD_EXIT_LIMIT_SEC),
        "worker_time_ok": elapsed < 560.0,
    }

    Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
