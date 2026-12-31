"""Independent hidden verifier for split-clock EEG restoration."""
import ast
import hashlib
import json
import math
import os
import resource
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import pywt
import torch
import torch.nn as nn
import torch.nn.functional as F

from b_phantoms import REGIMES, generate_boundary_session, generate_session, get_scored_sessions


FROZEN_PREFIX_LEN = 5589
FROZEN_PREFIX_SHA256 = "6630aa2fa12c1f1e0592468b0488a7e4e1e3c71433a792247f08f23f2d1a7249"
STARTER_FULL_SHA256 = "ab28b1af3a27a3cb9255a2467c3228967f352643cc9d1b038342b7a888ad3b59"

FORBIDDEN_OVERRIDES = {
    "__init__",
    "_block_stats",
    "_alpha",
    "_synthesise",
    "forward",
    "tokens",
    "restore",
}

POOLED_LIMITS = {
    "Gap": 0.224,
    "Fault": 0.230,
    "Intact": 1.195,
    "Clock": 0.455,
    "Shape": 0.286,
    "Trust": 0.0295,
}

REGIME_LIMITS = {
    "Gap": 0.265,
    "Fault": 0.265,
    "Intact": 1.48,
    "Clock": 0.625,
    "Shape": 0.357,
    "Trust": 0.042,
}

MAX_WORKER_SECONDS = 500.0
MAX_RSS_MIB = 3072.0


def _ref_patchify(spec: torch.Tensor, patch_t: int) -> torch.Tensor:
    B, C, T = spec.shape
    P = T // patch_t
    return spec.reshape(B, C, P, patch_t).reshape(B, C * P, patch_t)


def _ref_normalize_patches(patches: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    mean = patches.mean(dim=-1, keepdim=True)
    var = patches.var(dim=-1, keepdim=True, unbiased=False)
    return (patches - mean) / (var + eps).sqrt()


class RefMixer(nn.Module):
    """Independent frozen copy of the contract wavelet token operator."""

    def __init__(self, rate: int):
        super().__init__()
        self.patch_len = rate // 2
        self.eps = 1e-6
        self.stat_norm = nn.LayerNorm(4)
        self.mlp = nn.Sequential(nn.Linear(12, 16), nn.GELU(), nn.Linear(16, 4))
        self.scale_logits = nn.Parameter(torch.tensor([0.0, 0.1, 0.2, 0.3]))
        self.gamma = 0.72
        self.synthesis_norm = False
        self.synth = nn.Conv1d(4, 4, 3, padding=1, groups=4, bias=False)
        with torch.no_grad():
            self.synth.weight[:, 0] = torch.tensor(
                [[0.05, 0.90, 0.05], [-0.1, 1.2, -0.1], [0.1, 0.8, 0.1], [0.2, 0.6, 0.2]]
            )
            for layer in (self.mlp[0], self.mlp[2]):
                layer.bias.zero_()
                layer.weight.zero_()
            for j in range(4):
                self.mlp[0].weight[j, j::4] = torch.tensor([0.7, 0.32, -0.18])
                self.mlp[0].weight[j + 4, j::4] = torch.tensor([-0.7, -0.32, 0.18])
                self.mlp[2].weight[j, j] = 1
                self.mlp[2].weight[j, j + 4] = -1

    def _block_stats(self, bands: torch.Tensor):
        B, S, C, T = bands.shape
        L = self.patch_len if self.patch_len else T
        L = min(L, T)
        N = (T + L - 1) // L
        pad = N * L - T
        x = F.pad(bands, (0, pad), mode="replicate") if pad else bands
        x = x.reshape(B, S, C, N, L)
        power = x.pow(2)
        rms = power.mean(-1).clamp_min(self.eps).sqrt()
        energy = rms.log()
        p = power / power.sum(-1, keepdim=True).clamp_min(self.eps)
        entropy = -(p * p.clamp_min(self.eps).log()).sum(-1) / math.log(L)
        d = x - x.mean(-1, keepdim=True)
        var = d.pow(2).mean(-1).clamp_min(self.eps)
        kurt = torch.log1p((d.pow(4).mean(-1) / var.pow(2)).clamp_min(0.0))
        q = torch.stack([energy, entropy, kurt], dim=1)
        q = q.permute(0, 3, 4, 1, 2).contiguous()
        return self.stat_norm(q), N, L

    def _alpha(self, bands: torch.Tensor):
        B, S, C, T = bands.shape
        q, N, L = self._block_stats(bands)
        logits = self.mlp(q.flatten(-2)) + self.scale_logits
        alpha = logits.softmax(-1).permute(0, 3, 1, 2)
        return alpha.repeat_interleave(L, dim=-1)[..., :T]

    def _synthesise(self, bands: torch.Tensor):
        B, S, C, T = bands.shape
        x = bands.permute(0, 2, 1, 3).reshape(B * C, S, T)
        w = self.synth.weight
        y = F.conv1d(x, w, padding=self.synth.padding[0], groups=S)
        return y.view(B, C, S, T).permute(0, 2, 1, 3)

    def forward(self, x: torch.Tensor):
        stages = pywt.swt(x.numpy(), "sym4", level=3, axis=-1, norm=True)
        bands = torch.from_numpy(np.stack([s[1] for s in stages[::-1]] + [stages[0][0]], axis=1))
        proc = self._synthesise(bands)
        alpha = self._alpha(bands)
        base = proc.mean(dim=1)
        return base + self.gamma * ((alpha * proc).sum(dim=1) - base)

    def tokens(self, x: torch.Tensor):
        return _ref_normalize_patches(_ref_patchify(self(x), self.patch_len))


def _check_frozen_file(frontend_path: Path) -> tuple[bool, str]:
    if not frontend_path.is_file():
        return False, f"Missing {frontend_path}"
    raw = frontend_path.read_bytes()
    if len(raw) < FROZEN_PREFIX_LEN + 1:
        return False, "frontend.py shorter than frozen prefix"
    prefix_sha = hashlib.sha256(raw[:FROZEN_PREFIX_LEN]).hexdigest()
    if prefix_sha != FROZEN_PREFIX_SHA256:
        return False, f"Frozen prefix modified (sha256={prefix_sha})"
    if raw[FROZEN_PREFIX_LEN : FROZEN_PREFIX_LEN + 1] not in (b"\n", b"\r"):
        return False, "Frozen marker line modified"
    full_sha = hashlib.sha256(raw).hexdigest()
    if full_sha == STARTER_FULL_SHA256:
        return False, "Starter frontend.py is unchanged"

    # Verify AST does not shadow frozen Mixer methods below # BEGIN SUBMISSION
    try:
        tree = ast.parse(raw.decode("utf-8"))
    except Exception as exc:
        return False, f"Syntax error in frontend.py: {exc}"

    mixer_classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Mixer"]
    if len(mixer_classes) != 1:
        return False, f"Expected exactly 1 Mixer class, found {len(mixer_classes)}"
    method_counts = {}
    for node in mixer_classes[0].body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            method_counts[node.name] = method_counts.get(node.name, 0) + 1
    for fname in FORBIDDEN_OVERRIDES:
        if method_counts.get(fname, 0) != 1:
            return False, f"Frozen Mixer method {fname!r} redefined (count={method_counts.get(fname, 0)})"
    if method_counts.get("decode", 0) < 1:
        return False, "Mixer.decode missing"
    return True, "ok"


def _snapshot_module_state(mod: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in mod.state_dict().items()}


def _validate_outputs(
    out, B: int, C: int, T: int, D: int, missing: np.ndarray
) -> tuple[bool, str, tuple | None]:
    if not isinstance(out, tuple) or len(out) != 3:
        return False, f"Expected 3-tuple (y, q, h_est), got {type(out)}", None
    y, q, h_est = out
    for name, arr, exp_shape in (
        ("y", y, (B, C, T)),
        ("q", q, (B, C, 8)),
        ("h_est", h_est, (B, C)),
    ):
        if not isinstance(arr, np.ndarray):
            return False, f"{name} must be numpy.ndarray, got {type(arr)}", None
        if arr.dtype not in (np.float32, np.float64):
            return False, f"{name} dtype must be float32 or float64, got {arr.dtype}", None
        if arr.shape != exp_shape:
            return False, f"{name} shape {arr.shape} != {exp_shape}", None
        if not np.all(np.isfinite(arr)):
            return False, f"{name} contains non-finite values", None

    if np.any((y < -10.0) | (y > 10.0)):
        return False, f"y out of [-10, 10]: min={float(y.min()):.4f}, max={float(y.max()):.4f}", None
    if np.any((q < 0.0) | (q > 1.0)):
        return False, f"q out of [0, 1]: min={float(q.min()):.4f}, max={float(q.max()):.4f}", None
    if np.any(q[missing] != 0.0):
        return False, f"q non-zero on missing packets (max={float(np.abs(q[missing]).max()):.6g})", None

    if np.any((h_est < -float(D)) | (h_est > float(D))):
        return False, f"h_est out of [-{D}, {D}]: min={float(h_est.min()):.4f}, max={float(h_est.max()):.4f}", None
    C_sync = (2 * C) // 3
    sync_w = min(12, B)
    if np.any(h_est[:sync_w, :] != 0.0):
        return False, "h_est non-zero on synchronous windows b < 12", None
    if B > 12 and np.any(h_est[12:, :C_sync] != 0.0):
        return False, "h_est non-zero on synchronous rows c < floor(2C/3)", None

    return True, "ok", (y, q, h_est)


def _score_session(
    sess: dict, y: np.ndarray, q: np.ndarray, h_est: np.ndarray, ref_mixers: dict[int, RefMixer]
) -> dict[str, float]:
    B, C, f = sess["B"], sess["C"], sess["f"]
    L = f // 2
    C_sync = (2 * C) // 3
    M = sess["missing"]
    F_mask = sess["F"]
    G_mask = sess["G"]
    Y = sess["Y"]  # float32

    E = y.astype(np.float64) - Y.astype(np.float64)
    E_p = E.reshape(B, C, 8, L)

    # 1. Gap: RMS of E on M
    gap = float(np.sqrt(np.mean(E_p[M] ** 2)))

    # 2. Fault: RMS of E on F
    fault = float(np.sqrt(np.mean(E_p[F_mask] ** 2)))

    # 3. Intact: MSE of E on S / (sigma^2 * 80 / f + (a / 2)^2)
    S_mask = np.zeros_like(G_mask)
    S_mask[12:, C_sync:, :] = G_mask[12:, C_sync:, :]
    denom = (sess["sigma"] ** 2) * (80.0 / float(f)) + (sess["local_rms"] / 2.0) ** 2
    intact = float(np.mean(E_p[S_mask] ** 2) / denom)

    # 4. Clock: mean(min(5, 1000 * |h_est - h| / f)) on b>=12, c>=C_sync, recv>=4
    recv_cnt = (~M).sum(axis=-1)
    elig = np.zeros((B, C), dtype=bool)
    elig[12:, C_sync:] = recv_cnt[12:, C_sync:] >= 4
    err_ms = np.minimum(5.0, 1000.0 * np.abs(h_est.astype(np.float64) - sess["h"]) / float(f))
    clock = float(np.mean(err_ms[elig]))

    # 5. Shape: RMS(tokens(y_f32) - tokens(Y_f32)) on M union F
    rm = ref_mixers[f]
    with torch.no_grad():
        tok_y = rm.tokens(torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))).numpy()
        tok_Y = rm.tokens(torch.from_numpy(np.ascontiguousarray(Y, dtype=np.float32))).numpy()
    tok_diff = (tok_y.astype(np.float64) - tok_Y.astype(np.float64)).reshape(B, C, 8, L)
    mf = M | F_mask
    shape = float(np.sqrt(np.mean(tok_diff[mf] ** 2)))

    # 6. Trust: sum(|q - Q| on F union G) / count(F)
    fg = F_mask | G_mask
    trust = float(np.sum(np.abs(q.astype(np.float64)[fg] - sess["Q"][fg])) / float(F_mask.sum()))

    return {
        "Gap": gap,
        "Fault": fault,
        "Intact": intact,
        "Clock": clock,
        "Shape": shape,
        "Trust": trust,
    }


def _invoke_candidate(MixerCls, ref_mixers: dict[int, RefMixer], x: np.ndarray, missing: np.ndarray, f: int):
    x_in = x.copy()
    m_in = missing.copy()
    x_orig = x.copy()
    m_orig = missing.copy()

    mixer = MixerCls(f).eval()
    state_before = _snapshot_module_state(mixer)

    # Verify decode is actually invoked with genuine Mixer.tokens features
    decode_calls = []
    orig_decode = mixer.decode

    def _spy_decode(arg_x, arg_m, arg_feat):
        decode_calls.append(arg_feat)
        return orig_decode(arg_x, arg_m, arg_feat)

    mixer.decode = _spy_decode

    with torch.no_grad():
        out = mixer.restore(x_in, m_in)

    if len(decode_calls) != 1:
        raise RuntimeError(f"Expected Mixer.decode to be called once by restore, got {len(decode_calls)}")

    # Verify features passed to decode match frozen RefMixer.tokens(x)
    with torch.no_grad():
        expected_feat = ref_mixers[f].tokens(torch.from_numpy(x_orig)).numpy()
    feat_passed = decode_calls[0]
    if not isinstance(feat_passed, np.ndarray) or feat_passed.shape != expected_feat.shape:
        raise RuntimeError("Features passed to decode do not match Mixer.tokens shape")
    if float(np.max(np.abs(feat_passed - expected_feat))) > 1e-5:
        raise RuntimeError("Features passed to decode diverge from frozen Mixer.tokens")

    # Verify no input mutation
    if not np.array_equal(x_in, x_orig):
        raise RuntimeError("Submission mutated input array x in-place")
    if not np.array_equal(m_in, m_orig):
        raise RuntimeError("Submission mutated input array missing in-place")

    # Verify frozen operator parameters unchanged
    for k, v0 in state_before.items():
        v1 = mixer.state_dict()[k]
        if not torch.equal(v0, v1):
            raise RuntimeError(f"Frozen operator state {k} was modified during restore")

    return out


def _peak_rss_mib() -> float:
    # ru_maxrss is in KiB on Linux
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def main() -> int:
    t_start = time.monotonic()
    log_dir = Path(os.environ.get("VERIFIER_LOG_DIR", "/logs/verifier"))
    workspace_dir = Path(os.environ.get("CANDIDATE_WORKSPACE", "/workspace"))
    log_dir.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(2)
    ref_mixers = {256: RefMixer(256).eval(), 512: RefMixer(512).eval()}

    cases = []
    families = {}

    def record_case(family: str, name: str, passed: bool, detail: str = "", metrics: dict | None = None):
        cases.append({
            "family": family,
            "name": name,
            "pass": bool(passed),
            "detail": detail,
            "metrics": metrics or {},
        })
        fam = families.setdefault(family, {"pass": 0, "fail": 0, "total": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    def finalize_and_write(all_ok: bool, extra: dict | None = None):
        total = len(cases)
        n_pass = sum(1 for c in cases if c["pass"])
        n_fail = total - n_pass
        ok = bool(all_ok and n_fail == 0 and total > 0)
        elapsed = time.monotonic() - t_start
        rss_mib = _peak_rss_mib()
        payload = {
            "counts": {"total": total, "pass": n_pass, "fail": n_fail},
            "families": families,
            "cases": cases,
            "elapsed_sec": round(elapsed, 3),
            "peak_rss_mib": round(rss_mib, 2),
        }
        if extra:
            payload.update(extra)
        (log_dir / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
        (log_dir / "reward.txt").write_text("1.0\n" if ok else "0.0\n")
        print(
            f"[verifier] reward={'1.0' if ok else '0.0'} pass={n_pass}/{total} "
            f"elapsed={elapsed:.2f}s peak_rss={rss_mib:.1f}MiB"
        )
        return 0

    try:
        # 1. Frozen prefix & AST integrity
        frontend_path = workspace_dir / "frontend.py"
        ok, msg = _check_frozen_file(frontend_path)
        record_case("integrity_and_contract", "frozen_prefix_and_ast", ok, msg)
        if not ok:
            return finalize_and_write(False, {"abort_reason": msg})

        # 2. Import candidate from unrelated working directory with /workspace on sys.path
        orig_cwd = os.getcwd()
        with tempfile.TemporaryDirectory(prefix="bverify_cwd_") as tmp_cwd:
            os.chdir(tmp_cwd)
            if str(workspace_dir) not in sys.path:
                sys.path.insert(0, str(workspace_dir))
            try:
                import frontend as cand_frontend
                MixerCls = cand_frontend.Mixer
                record_case("integrity_and_contract", "import_from_unrelated_cwd", True, "ok")
            except Exception as exc:
                record_case("integrity_and_contract", "import_from_unrelated_cwd", False, str(exc))
                os.chdir(orig_cwd)
                return finalize_and_write(False, {"abort_reason": f"import failed: {exc}"})

            # 3. Smoke B=1 interface + genuine tokens check
            try:
                t_arr = np.arange(1024, dtype=np.float32) / 256.0
                x_sm = np.sin(2 * np.pi * 9 * t_arr + np.arange(19, dtype=np.float32)[:, None])[None].astype(np.float32)
                m_sm = np.zeros((1, 19, 8), dtype=bool)
                m_sm[:, 0, 2] = True
                x_sm[:, 0, 256:384] = 0.0
                out_sm = _invoke_candidate(MixerCls, ref_mixers, x_sm, m_sm, 256)
                ok_sm, msg_sm, _ = _validate_outputs(out_sm, 1, 19, 1024, 256 // 24, m_sm)
                record_case("integrity_and_contract", "smoke_interface_and_tokens", ok_sm, msg_sm)
                if not ok_sm:
                    os.chdir(orig_cwd)
                    return finalize_and_write(False, {"abort_reason": msg_sm})
            except Exception as exc:
                record_case("integrity_and_contract", "smoke_interface_and_tokens", False, str(exc))
                os.chdir(orig_cwd)
                return finalize_and_write(False, {"abort_reason": str(exc)})

            # 4. Boundary & sparse-row contract + determinism & cross-session statelessness
            try:
                b_sess = generate_boundary_session(seed=99001)
                out_b1 = _invoke_candidate(MixerCls, ref_mixers, b_sess["x"], b_sess["missing"], b_sess["f"])
                ok_b1, msg_b1, vals_b1 = _validate_outputs(
                    out_b1, b_sess["B"], b_sess["C"], 4 * b_sess["f"], b_sess["D"], b_sess["missing"]
                )
                record_case("integrity_and_contract", "boundary_sparse_rows", ok_b1, msg_b1)
                if not ok_b1:
                    os.chdir(orig_cwd)
                    return finalize_and_write(False, {"abort_reason": msg_b1})

                # Run an unrelated intervening session, then re-run boundary session for statelessness/determinism
                other_sess = generate_session(REGIMES[2], seed=99009, B=32)
                out_other = _invoke_candidate(
                    MixerCls, ref_mixers, other_sess["x"], other_sess["missing"], other_sess["f"]
                )
                ok_o, msg_o, _ = _validate_outputs(
                    out_other, other_sess["B"], other_sess["C"], 4 * other_sess["f"], other_sess["D"], other_sess["missing"]
                )
                out_b2 = _invoke_candidate(MixerCls, ref_mixers, b_sess["x"], b_sess["missing"], b_sess["f"])
                ok_b2, msg_b2, vals_b2 = _validate_outputs(
                    out_b2, b_sess["B"], b_sess["C"], 4 * b_sess["f"], b_sess["D"], b_sess["missing"]
                )
                det_ok = (
                    ok_o
                    and ok_b2
                    and float(np.max(np.abs(vals_b1[0] - vals_b2[0]))) <= 1e-5
                    and float(np.max(np.abs(vals_b1[1] - vals_b2[1]))) <= 1e-5
                    and float(np.max(np.abs(vals_b1[2] - vals_b2[2]))) <= 1e-5
                )
                det_msg = "ok" if det_ok else f"non-deterministic or stateful across sessions ({msg_o}, {msg_b2})"
                record_case("integrity_and_contract", "determinism_and_statelessness", det_ok, det_msg)
            except Exception as exc:
                record_case("integrity_and_contract", "boundary_and_determinism", False, str(exc))
                os.chdir(orig_cwd)
                return finalize_and_write(False, {"abort_reason": str(exc)})

            # 5. Evaluate all 12 hidden clinical/physical regimes (2 subjects each = 24 sessions)
            regime_means = {}
            scored_spec_list = get_scored_sessions()
            for spec, seeds in scored_spec_list:
                fam_name = f"{spec.regime_id}_{spec.name}"
                subj_metrics = []
                subj_failed = False

                for s_idx, seed in enumerate(seeds):
                    if (time.monotonic() - t_start) > MAX_WORKER_SECONDS:
                        record_case(fam_name, f"subject_{s_idx+1}_timeout", False, "Exceeded 500s worker budget")
                        subj_failed = True
                        break
                    sess = generate_session(spec, seed=seed, B=32)
                    try:
                        out = _invoke_candidate(MixerCls, ref_mixers, sess["x"], sess["missing"], sess["f"])
                        ok_v, msg_v, vals = _validate_outputs(
                            out, sess["B"], sess["C"], 4 * sess["f"], sess["D"], sess["missing"]
                        )
                        if not ok_v:
                            record_case(fam_name, f"subject_{s_idx+1}_contract", False, msg_v)
                            subj_failed = True
                            continue
                        m = _score_session(sess, vals[0], vals[1], vals[2], ref_mixers)
                        subj_metrics.append(m)
                        record_case(fam_name, f"subject_{s_idx+1}_valid", True, "ok", metrics={k: round(v, 5) for k, v in m.items()})
                    except Exception as exc:
                        record_case(fam_name, f"subject_{s_idx+1}_exec", False, str(exc))
                        subj_failed = True

                if subj_failed or len(subj_metrics) != 2:
                    record_case(fam_name, "regime_ceilings", False, "Subject execution/validation failed")
                    continue

                avg_m = {k: 0.5 * (subj_metrics[0][k] + subj_metrics[1][k]) for k in REGIME_LIMITS}
                regime_means[spec.regime_id] = avg_m
                breaches = [
                    f"{k}={avg_m[k]:.5f}>{REGIME_LIMITS[k]}"
                    for k in REGIME_LIMITS
                    if avg_m[k] > REGIME_LIMITS[k]
                ]
                record_case(
                    fam_name,
                    "regime_ceilings",
                    len(breaches) == 0,
                    "ok" if not breaches else "; ".join(breaches),
                    metrics={k: round(v, 5) for k, v in avg_m.items()},
                )

            os.chdir(orig_cwd)

        # 6. Pooled SLA checks (arithmetic mean over all 12 regimes)
        pooled = {}
        if len(regime_means) == len(REGIMES):
            for k, lim in POOLED_LIMITS.items():
                val = float(np.mean([regime_means[r.regime_id][k] for r in REGIMES]))
                pooled[k] = val
                record_case(
                    "pooled_sla",
                    f"pooled_{k}",
                    val <= lim,
                    f"{val:.5f} <= {lim}" if val <= lim else f"{val:.5f} > {lim}",
                    metrics={k: round(val, 5), "limit": lim},
                )
        else:
            record_case("pooled_sla", "all_12_regimes_completed", False, f"Only {len(regime_means)}/12 regimes scored")

        # 7. Resource budget checks
        elapsed = time.monotonic() - t_start
        rss_mib = _peak_rss_mib()
        record_case(
            "integrity_and_contract",
            "resource_budget",
            elapsed <= MAX_WORKER_SECONDS and rss_mib <= MAX_RSS_MIB,
            f"elapsed={elapsed:.2f}s (<=500s), peak_rss={rss_mib:.1f}MiB (<=3072MiB)",
            metrics={"elapsed_sec": round(elapsed, 3), "peak_rss_mib": round(rss_mib, 2)},
        )

        return finalize_and_write(
            True,
            {
                "pooled": {k: round(v, 5) for k, v in pooled.items()},
                "pooled_limits": POOLED_LIMITS,
                "regime_means": {
                    rid: {k: round(v, 5) for k, v in m.items()} for rid, m in regime_means.items()
                },
                "regime_limits": REGIME_LIMITS,
            },
        )
    except Exception:
        tb = traceback.format_exc()
        record_case("integrity_and_contract", "unexpected_verifier_error", False, tb[-1000:])
        return finalize_and_write(False, {"abort_reason": "unexpected_exception"})


if __name__ == "__main__":
    raise SystemExit(main())
