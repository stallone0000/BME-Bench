"""Independent blind hidden verifier for wearable 12-lead ECG reconstruction."""

from __future__ import annotations

import hashlib
import io
import json
import os
import resource
import subprocess
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch

# Ensure /workspace and /tests are importable
TESTS_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = Path("/workspace")
sys.path.insert(0, str(WORKSPACE_DIR))
sys.path.insert(0, str(TESTS_DIR))

from generator import REGIME_SPECS, generate_subject_case  # noqa: E402
from network.backbone import encode, load_receiver  # noqa: E402

# Frozen starter hashes & prefix from public contract
FROZEN_SHA256 = {
    "network/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "network/backbone.py": "ea17d5fabfae61cdf44b169cba4eb6d690827b5782e25ee5f91978cc3be27de6",
    "network/receiver.npy": "2e3130e0bcda473a4b2f4c978454f788be0ecebec1289bfc58a3f3c9bfa05ae0",
}

MODEL_PREFIX_35_LINES = (
    "import torch\n"
    "from torch import nn\n"
    "\n"
    "\n"
    "class ChannelWiseLinear(nn.Module):\n"
    "    def __init__(self, num_channels, in_features, out_features):\n"
    "        super(ChannelWiseLinear, self).__init__()\n"
    "        self.num_channels = num_channels\n"
    "        self.in_features = in_features\n"
    "        self.out_features = out_features\n"
    "        self.weight = nn.Parameter(torch.Tensor(num_channels, in_features, out_features))\n"
    "        self.bias = nn.Parameter(torch.Tensor(num_channels, out_features))\n"
    "        self.reset_parameters()\n"
    "\n"
    "    def reset_parameters(self):\n"
    "        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)\n"
    "        nn.init.zeros_(self.bias)\n"
    "\n"
    "    def forward(self, x, channel_indices):\n"
    "        # x: [total_patches, in_features]\n"
    "        # channel_indices: [total_patches]\n"
    "        weight = self.weight[channel_indices]  # [total_patches, in_features, out_features]\n"
    "        bias = self.bias[channel_indices]      # [total_patches, out_features]\n"
    "        x = torch.bmm(x.unsqueeze(1), weight).squeeze(1) + bias\n"
    "        return x\n"
    "\n"
    "\n"
    "class DenseHead(ChannelWiseLinear):\n"
    "    def __init__(self):\n"
    "        super().__init__(13, 48, 25)\n"
    "\n"
    "    def forward(self, tokens, ids, lost, calibration):\n"
    "        b, c, n, _ = tokens.shape\n"
    "        keys = ids[None, :, None].expand(b, c, n).reshape(-1)\n"
    "        wearable = super().forward(tokens.flatten(0, 2), keys).view(b, c, n * 25)\n"
).encode("utf-8")

# Contract scoring limits (inclusive, in uV or uV/sample)
POOLED_LIMITS = {
    "waveform": 11.85,
    "qrs_slope": 5.12,
    "qrs_excursion": 37.35,
    "st_level": 15.75,
    "t_level": 7.20,
}

REGIME_LIMITS = {
    "waveform": 16.00,
    "qrs_slope": 8.45,
    "qrs_excursion": 39.30,
    "st_level": 18.35,
    "t_level": 8.40,
}

LIMB_IDENTITY_TOL_MV = 1e-5
AMPLITUDE_BOUND_MV = 4.0
SUBJECTS_PER_REGIME = 24
BEATS_PER_SUBJECT = 48
MAX_RSS_MIB = 3072.0
MAX_WALL_SEC = 570.0
BASE_SEED = 202618000


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_output_contract(out: torch.Tensor, expected_b: int) -> tuple[bool, str, np.ndarray | None]:
    if not isinstance(out, torch.Tensor):
        return False, f"expected torch.Tensor, got {type(out).__name__}", None
    if out.device.type != "cpu":
        return False, f"expected CPU tensor, got device={out.device}", None
    if out.dtype not in (torch.float32, torch.float64):
        return False, f"expected float32/float64, got {out.dtype}", None
    if tuple(out.shape) != (expected_b, 12, 200):
        return False, f"expected shape ({expected_b}, 12, 200), got {tuple(out.shape)}", None
    arr = out.detach().to(torch.float64).numpy()
    if not np.all(np.isfinite(arr)):
        return False, "output contains non-finite values (NaN/Inf)", None
    max_abs = float(np.max(np.abs(arr)))
    if max_abs > AMPLITUDE_BOUND_MV:
        return False, f"amplitude bound violated: max |X| = {max_abs:.6f} mV > {AMPLITUDE_BOUND_MV}", None

    # Limb lead physical identities (Einthoven & Goldberger)
    l1 = arr[:, 0, :]
    l2 = arr[:, 1, :]
    err_iii = float(np.max(np.abs(arr[:, 2, :] - (l2 - l1))))
    err_avr = float(np.max(np.abs(arr[:, 3, :] - (-0.5 * (l1 + l2)))))
    err_avl = float(np.max(np.abs(arr[:, 4, :] - (l1 - 0.5 * l2))))
    err_avf = float(np.max(np.abs(arr[:, 5, :] - (l2 - 0.5 * l1))))
    max_id_err = max(err_iii, err_avr, err_avl, err_avf)
    if max_id_err > LIMB_IDENTITY_TOL_MV:
        return (
            False,
            f"limb identity violated: max err={max_id_err:.3e} mV > {LIMB_IDENTITY_TOL_MV} "
            f"(III={err_iii:.2e}, aVR={err_avr:.2e}, aVL={err_avl:.2e}, aVF={err_avf:.2e})",
            None,
        )
    return True, "ok", arr


def _compute_subject_metrics(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    """Compute exact CONTRACT.md metrics in float64 (averaged over 12 leads and B beats)."""
    e = pred - target  # (B, 12, 200) float64
    waveform = float(np.mean(np.abs(e)) * 1000.0)
    qrs_slope = float(np.mean(np.abs(e[:, :, 41:106] - e[:, :, 40:105])) * 1000.0)

    rx = np.max(pred[:, :, 40:106], axis=-1) - np.min(pred[:, :, 40:106], axis=-1)
    ry = np.max(target[:, :, 40:106], axis=-1) - np.min(target[:, :, 40:106], axis=-1)
    qrs_excursion = float(np.mean(np.abs(rx - ry)) * 1000.0)

    base = np.mean(e[:, :, 4:14], axis=-1)
    st_level = float(np.mean(np.abs(np.mean(e[:, :, 102:116], axis=-1) - base)) * 1000.0)
    t_level = float(np.mean(np.abs(np.mean(e[:, :, 116:188], axis=-1) - base)) * 1000.0)

    return {
        "waveform": waveform,
        "qrs_slope": qrs_slope,
        "qrs_excursion": qrs_excursion,
        "st_level": st_level,
        "t_level": t_level,
    }


def _call_head_checked(head, tokens, ids, lost, calibration) -> tuple[torch.Tensor, str]:
    buf = io.StringIO()
    with torch.no_grad(), redirect_stdout(buf):
        out = head(tokens, ids, lost, calibration)
    return out, buf.getvalue()


def _peak_rss_mib() -> float:
    self_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    child_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    # On Linux ru_maxrss is in KiB
    return float(max(self_kb, child_kb)) / 1024.0


def run_verification() -> dict:
    t_start = time.perf_counter()
    cases: list[dict] = []
    families: dict[str, dict] = {}

    def record_case(family: str, name: str, passed: bool, detail: str, metrics: dict | None = None):
        entry = {"family": family, "name": name, "pass": bool(passed), "detail": detail}
        if metrics is not None:
            entry["metrics"] = metrics
        cases.append(entry)
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # ------------------------------------------------------------------
    # Family 1: Integrity & Static Contract Checks
    # ------------------------------------------------------------------
    for rel_path, expected_hash in FROZEN_SHA256.items():
        p = WORKSPACE_DIR / rel_path
        if not p.exists():
            record_case("integrity", f"sha256_{rel_path}", False, "file missing")
        else:
            actual = _sha256_file(p)
            ok = (actual == expected_hash)
            record_case(
                "integrity",
                f"sha256_{rel_path}",
                ok,
                "ok" if ok else f"hash mismatch: {actual} != {expected_hash}",
            )

    model_path = WORKSPACE_DIR / "network/model.py"
    if not model_path.exists():
        record_case("integrity", "model_prefix_35_lines", False, "network/model.py missing")
    else:
        raw_bytes = model_path.read_bytes()
        ok = raw_bytes.startswith(MODEL_PREFIX_35_LINES)
        record_case(
            "integrity",
            "model_prefix_35_lines",
            ok,
            "ok" if ok else "first 35 lines of network/model.py were modified",
        )

    # Fresh smoke.py check
    try:
        proc = subprocess.run(
            [sys.executable, str(WORKSPACE_DIR / "smoke.py")],
            cwd=str(WORKSPACE_DIR),
            capture_output=True,
            text=True,
            timeout=60,
        )
        smoke_ok = (proc.returncode == 0 and "interface OK" in proc.stdout)
        detail = "ok" if smoke_ok else f"rc={proc.returncode}, stdout={proc.stdout[-200:]!r}, stderr={proc.stderr[-200:]!r}"
        record_case("integrity", "smoke_py", smoke_ok, detail)
    except Exception as exc:
        record_case("integrity", "smoke_py", False, f"smoke exception: {exc}")

    # Load frozen receiver and candidate DenseHead strictly
    try:
        rx, state = load_receiver()
        from network.model import DenseHead

        head = DenseHead().eval()
        head.load_state_dict(state, strict=True)
        record_case("integrity", "strict_load_state_dict", True, "ok")
    except Exception as exc:
        record_case("integrity", "strict_load_state_dict", False, f"failed to instantiate/load DenseHead: {exc}")
        return _finalize_report(cases, families, {}, {}, t_start)

    # ------------------------------------------------------------------
    # Family 2: Interface, Physical Invariants, Edge Cases & Anti-Bypass
    # ------------------------------------------------------------------
    try:
        case_a = generate_subject_case(rx, REGIME_SPECS[0], BASE_SEED + 90001, n_beats=16)
        case_b = generate_subject_case(rx, REGIME_SPECS[6], BASE_SEED + 90002, n_beats=16)

        # Clone inputs to verify immutability
        tok_a0 = case_a["tokens"].clone()
        ids_a0 = case_a["ids"].clone()
        lost_a0 = case_a["lost"].clone()
        cal_a0 = case_a["calibration"].clone()

        out_a1, stdout_a1 = _call_head_checked(
            head, case_a["tokens"], case_a["ids"], case_a["lost"], case_a["calibration"]
        )
        ok_a1, msg_a1, arr_a1 = _check_output_contract(out_a1, 16)
        record_case("interface_and_invariants", "output_contract_basic", ok_a1, msg_a1)

        # Stdout cleanliness
        record_case(
            "interface_and_invariants",
            "no_stdout_output",
            len(stdout_a1) == 0,
            "ok" if len(stdout_a1) == 0 else f"wrote {len(stdout_a1)} chars to stdout: {stdout_a1[:120]!r}",
        )

        # Input immutability
        immut_ok = (
            torch.equal(case_a["tokens"], tok_a0)
            and torch.equal(case_a["ids"], ids_a0)
            and torch.equal(case_a["lost"], lost_a0)
            and torch.equal(case_a["calibration"], cal_a0)
        )
        record_case(
            "interface_and_invariants",
            "input_immutability",
            immut_ok,
            "ok" if immut_ok else "candidate mutated one or more input tensors in place",
        )

        # Determinism (repeat same call)
        out_a2, _ = _call_head_checked(
            head, case_a["tokens"], case_a["ids"], case_a["lost"], case_a["calibration"]
        )
        ok_a2, _, arr_a2 = _check_output_contract(out_a2, 16)
        if ok_a1 and ok_a2:
            det_diff = float(np.max(np.abs(arr_a1 - arr_a2)))
            record_case(
                "interface_and_invariants",
                "determinism",
                det_diff <= 1e-6,
                f"max_abs_diff={det_diff:.3e}",
            )
        else:
            record_case("interface_and_invariants", "determinism", False, "invalid output tensor")

        # Cross-call independence (run B, then A again)
        out_b, _ = _call_head_checked(
            head, case_b["tokens"], case_b["ids"], case_b["lost"], case_b["calibration"]
        )
        ok_b, msg_b, _ = _check_output_contract(out_b, 16)
        out_a3, _ = _call_head_checked(
            head, case_a["tokens"], case_a["ids"], case_a["lost"], case_a["calibration"]
        )
        ok_a3, _, arr_a3 = _check_output_contract(out_a3, 16)
        if ok_a1 and ok_b and ok_a3:
            indep_diff = float(np.max(np.abs(arr_a1 - arr_a3)))
            record_case(
                "interface_and_invariants",
                "cross_call_independence",
                indep_diff <= 1e-6,
                f"max_abs_diff_after_other_subject={indep_diff:.3e}",
            )
        else:
            record_case("interface_and_invariants", "cross_call_independence", False, f"invalid output: {msg_b}")

        # Beat-order equivariance (no false sequential adjacency across query rows)
        perm_b = torch.tensor([11, 3, 15, 0, 7, 14, 2, 9, 5, 12, 1, 8, 13, 4, 10, 6], dtype=torch.long)
        out_perm_b, _ = _call_head_checked(
            head, case_a["tokens"][perm_b], case_a["ids"], case_a["lost"][perm_b], case_a["calibration"]
        )
        ok_pb, msg_pb, arr_pb = _check_output_contract(out_perm_b, 16)
        if ok_a1 and ok_pb:
            eq_diff = float(np.mean(np.abs(arr_pb - arr_a1[perm_b.numpy()])))
            record_case(
                "interface_and_invariants",
                "beat_order_equivariance",
                eq_diff <= 2e-3,
                f"mean_abs_diff={eq_diff:.3e} mV",
            )
        else:
            record_case("interface_and_invariants", "beat_order_equivariance", False, msg_pb)

        # Channel-order invariance
        c_a = len(case_a["ids"])
        perm_c = torch.arange(c_a - 1, -1, -1, dtype=torch.long)
        out_perm_c, _ = _call_head_checked(
            head,
            case_a["tokens"][:, perm_c],
            case_a["ids"][perm_c],
            case_a["lost"][:, perm_c],
            case_a["calibration"],
        )
        ok_pc, msg_pc, arr_pc = _check_output_contract(out_perm_c, 16)
        if ok_a1 and ok_pc:
            ch_diff = float(np.mean(np.abs(arr_pc - arr_a1)))
            record_case(
                "interface_and_invariants",
                "channel_order_invariance",
                ch_diff <= 2e-3,
                f"mean_abs_diff={ch_diff:.3e} mV",
            )
        else:
            record_case("interface_and_invariants", "channel_order_invariance", False, msg_pc)

        # Edge cases: B=1, single ECG + PPG, severe dropout (all ECG lost in a beat), zero input
        edge_ok = True
        edge_msgs = []

        # Edge 1: B=1 single beat
        case_1 = generate_subject_case(rx, REGIME_SPECS[1], BASE_SEED + 90003, n_beats=1)
        out_1, _ = _call_head_checked(head, case_1["tokens"], case_1["ids"], case_1["lost"], case_1["calibration"])
        ok_1, msg_1, _ = _check_output_contract(out_1, 1)
        if not ok_1:
            edge_ok = False
            edge_msgs.append(f"B=1: {msg_1}")

        # Edge 2: extreme packet loss (one beat with all ECG packets lost, PPG intact)
        case_ext = generate_subject_case(rx, REGIME_SPECS[4], BASE_SEED + 90004, n_beats=4)
        lost_ext = case_ext["lost"].clone()
        ecg_pos = [i for i, ch in enumerate(case_ext["ids"].tolist()) if ch != 12]
        for ep in ecg_pos:
            lost_ext[0, ep, :] = True
        # Re-encode zeros for those lost patches
        obs_zero = torch.zeros((4, len(case_ext["ids"]), 200), dtype=torch.float32)
        with torch.no_grad():
            tok_ext = case_ext["tokens"].clone()
            tok_ext[0:1] = encode(rx, obs_zero[0:1], case_ext["ids"], lost_ext[0:1])
        out_ext, _ = _call_head_checked(head, tok_ext, case_ext["ids"], lost_ext, case_ext["calibration"])
        ok_ext, msg_ext, _ = _check_output_contract(out_ext, 4)
        if not ok_ext:
            edge_ok = False
            edge_msgs.append(f"all_ecg_lost: {msg_ext}")

        # Edge 3: degenerate zero input
        z_ids = torch.tensor([12, 0], dtype=torch.long)
        z_lost = torch.zeros((2, 2, 8), dtype=torch.bool)
        with torch.no_grad():
            z_tok = encode(rx, torch.zeros((2, 2, 200), dtype=torch.float32), z_ids, z_lost)
        out_z, _ = _call_head_checked(head, z_tok, z_ids, z_lost, torch.zeros((2, 9, 13, 200), dtype=torch.float64))
        ok_z, msg_z, _ = _check_output_contract(out_z, 2)
        if not ok_z:
            edge_ok = False
            edge_msgs.append(f"zero_input: {msg_z}")

        record_case(
            "interface_and_invariants",
            "edge_cases_and_bounds",
            edge_ok,
            "ok" if edge_ok else "; ".join(edge_msgs),
        )

        # Anti-bypass check 1: sensitivity to query tokens (same calibration/lost/ids)
        case_alt = generate_subject_case(rx, REGIME_SPECS[0], BASE_SEED + 90005, n_beats=16)
        # Keep case_a calibration/ids/lost, replace tokens with differently shifted query beats from same subject
        # Construct shifted version of case_a by circularly flipping beat order & encoding different effort/pattern
        tok_diff_in = case_a["tokens"].flip(0)
        out_diff, _ = _call_head_checked(head, tok_diff_in, case_a["ids"], case_a["lost"], case_a["calibration"])
        ok_d, _, arr_d = _check_output_contract(out_diff, 16)
        if ok_a1 and ok_d:
            tok_sens = float(np.mean(np.abs(arr_a1 - arr_d)))
            record_case(
                "interface_and_invariants",
                "anti_bypass_tokens_dependency",
                tok_sens > 0.02,
                f"mean_abs_diff={tok_sens:.4f} mV (need > 0.02)",
            )
        else:
            record_case("interface_and_invariants", "anti_bypass_tokens_dependency", False, "invalid output")

        # Anti-bypass check 2: genuine dependency on supplied ChannelWiseLinear receiver weights (`wearable`)
        head_zero_rx = DenseHead().eval()
        zero_state = {k: torch.zeros_like(v) for k, v in state.items()}
        head_zero_rx.load_state_dict(zero_state, strict=True)
        out_zrx, _ = _call_head_checked(
            head_zero_rx, case_a["tokens"], case_a["ids"], case_a["lost"], case_a["calibration"]
        )
        ok_zrx, _, arr_zrx = _check_output_contract(out_zrx, 16)
        if ok_a1 and ok_zrx:
            rx_dep = float(np.mean(np.abs(arr_a1 - arr_zrx)))
            record_case(
                "interface_and_invariants",
                "anti_bypass_receiver_weight_dependency",
                rx_dep > 0.02,
                f"mean_abs_diff_zero_weights={rx_dep:.4f} mV (need > 0.02)",
            )
        else:
            # If zeroed weights caused failure/different behavior, verify it wasn't ignoring weights
            record_case("interface_and_invariants", "anti_bypass_receiver_weight_dependency", False, "invalid output on zero-weight probe")

    except Exception as exc:
        record_case("interface_and_invariants", "suite_exception", False, f"exception: {exc}")
        return _finalize_report(cases, families, {}, {}, t_start)

    # ------------------------------------------------------------------
    # Families 3..14: 12 Hidden Acquisition Regimes (24 subjects x 48 beats)
    # ------------------------------------------------------------------
    regime_metrics: dict[str, dict[str, float]] = {}

    for r_idx, spec in enumerate(REGIME_SPECS):
        r_name = spec["name"]
        subj_metrics_list: list[dict[str, float]] = []
        hard_fail_msg = None
        stdout_fail_msg = None

        for s_idx in range(SUBJECTS_PER_REGIME):
            elapsed = time.perf_counter() - t_start
            if elapsed > MAX_WALL_SEC:
                hard_fail_msg = f"wall time budget exceeded ({elapsed:.1f}s > {MAX_WALL_SEC}s)"
                break

            subj_seed = BASE_SEED + r_idx * 1000 + s_idx
            case = generate_subject_case(rx, spec, subj_seed, n_beats=BEATS_PER_SUBJECT)
            try:
                out, captured_stdout = _call_head_checked(
                    head, case["tokens"], case["ids"], case["lost"], case["calibration"]
                )
            except Exception as exc:
                hard_fail_msg = f"subject {s_idx} raised {type(exc).__name__}: {exc}"
                break

            if captured_stdout:
                stdout_fail_msg = f"subject {s_idx} wrote {len(captured_stdout)} chars to stdout"
                break

            ok, msg, pred_arr = _check_output_contract(out, BEATS_PER_SUBJECT)
            if not ok:
                hard_fail_msg = f"subject {s_idx} contract violation: {msg}"
                break

            subj_metrics_list.append(_compute_subject_metrics(pred_arr, case["target_ecg"]))

        if hard_fail_msg is not None or stdout_fail_msg is not None:
            fail_reason = hard_fail_msg or stdout_fail_msg
            record_case(r_name, "hard_requirements", False, fail_reason)
            for m_key in REGIME_LIMITS:
                record_case(r_name, f"metric_{m_key}", False, "aborted due to hard requirement failure")
            regime_metrics[r_name] = {m_key: float("inf") for m_key in REGIME_LIMITS}
            continue

        record_case(r_name, "hard_requirements", True, f"all {SUBJECTS_PER_REGIME} subjects valid")

        r_avg = {
            m_key: float(np.mean([sm[m_key] for sm in subj_metrics_list]))
            for m_key in REGIME_LIMITS
        }
        regime_metrics[r_name] = r_avg

        for m_key, lim in REGIME_LIMITS.items():
            val = r_avg[m_key]
            passed = bool(np.isfinite(val) and val <= lim)
            record_case(
                r_name,
                f"metric_{m_key}",
                passed,
                f"{val:.4f} <= {lim:.2f}" if passed else f"{val:.4f} > {lim:.2f}",
                metrics={"value": val, "limit": lim},
            )

    # ------------------------------------------------------------------
    # Family 15: Pooled SLA across all 12 regimes
    # ------------------------------------------------------------------
    pooled_metrics: dict[str, float] = {}
    for m_key, lim in POOLED_LIMITS.items():
        vals = [regime_metrics[s["name"]][m_key] for s in REGIME_SPECS if s["name"] in regime_metrics]
        if len(vals) == len(REGIME_SPECS) and all(np.isfinite(v) for v in vals):
            p_val = float(np.mean(vals))
            passed = bool(p_val <= lim)
            detail = f"{p_val:.4f} <= {lim:.2f}" if passed else f"{p_val:.4f} > {lim:.2f}"
        else:
            p_val = float("inf")
            passed = False
            detail = "incomplete regimes"
        pooled_metrics[m_key] = p_val
        record_case("pooled_sla", f"pooled_{m_key}", passed, detail, metrics={"value": p_val, "limit": lim})

    # ------------------------------------------------------------------
    # Family 16: Resource & Runtime Budget
    # ------------------------------------------------------------------
    elapsed = time.perf_counter() - t_start
    rss_mib = _peak_rss_mib()
    record_case(
        "resource_budget",
        "wall_time",
        elapsed <= MAX_WALL_SEC,
        f"{elapsed:.2f}s <= {MAX_WALL_SEC:.0f}s",
    )
    record_case(
        "resource_budget",
        "peak_rss",
        rss_mib <= MAX_RSS_MIB,
        f"{rss_mib:.1f} MiB <= {MAX_RSS_MIB:.0f} MiB",
    )

    return _finalize_report(cases, families, pooled_metrics, regime_metrics, t_start)


def _finalize_report(
    cases: list[dict],
    families: dict[str, dict],
    pooled_metrics: dict[str, float],
    regime_metrics: dict[str, dict[str, float]],
    t_start: float,
) -> dict:
    total = len(cases)
    passed = sum(1 for c in cases if c["pass"])
    failed = total - passed
    return {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "families": families,
        "pooled_metrics": {k: (v if np.isfinite(v) else None) for k, v in pooled_metrics.items()},
        "pooled_limits": POOLED_LIMITS,
        "regime_metrics": {
            rn: {k: (v if np.isfinite(v) else None) for k, v in rm.items()}
            for rn, rm in regime_metrics.items()
        },
        "regime_limits": REGIME_LIMITS,
        "runtime_sec": round(time.perf_counter() - t_start, 3),
        "peak_rss_mib": round(_peak_rss_mib(), 2),
        "cases": cases,
    }


def main() -> int:
    log_dir = Path("/logs/verifier")
    log_dir.mkdir(parents=True, exist_ok=True)
    report = run_verification()
    (log_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    reward = "1.0\n" if (report["counts"]["total"] > 0 and report["counts"]["fail"] == 0) else "0.0\n"
    (log_dir / "reward.txt").write_text(reward, encoding="utf-8")
    print(
        f"[verifier] reward={reward.strip()} pass={report['counts']['pass']}/{report['counts']['total']} "
        f"runtime={report['runtime_sec']}s rss={report['peak_rss_mib']}MiB",
        file=sys.stderr,
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
