"""Independent blind hidden verifier for switched two-bank polysomnogram reconstruction.

Strictly enforces /workspace/CONTRACT.md:
- Byte-for-byte integrity of frozen model files and PSG_Encoder prefix.
- Anti-bypass verification (no monkey-patching of forward/decoder/losses; encode invoked per batch).
- 12 adversarial clinical/physical regimes (B=240 epochs each) run on one CPU PSG_Encoder().eval()
  in inference order under torch.no_grad().
- Exact PyTorch CPU float32 scoring with float64 flow RMS, Neural mean, and regime pooling.
- Separate determinism, epoch-independence, and boundary/edge-case probe on a fresh encoder instance.
- Working memory budget check (<= 3072 MiB).
"""

from __future__ import annotations

import hashlib
import importlib
import json
import resource
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from hidden_generator import (
    EPOCH_LEN,
    NUM_CHANNELS,
    REGIMES,
    RegimeSpec,
    generate_regime_batch,
)

WORKSPACE = Path("/workspace")
LOG_DIR = Path("/logs/verifier")

# Frozen SHA-256 hashes from the public contract environment
FROZEN_SHA256 = {
    "model/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "model/masks.py": "3bba182cdd7a43548c80e2bd5a4ac9085dff8edd898896f94ee11456345ddcb0",
    "model/losses.py": "f312c4dba0cab92f6908b495f245fed72224399fde4dd93aaf66e8ae930a8b6a",
    "model/PSG_Decoder.py": "983d84b5dcf024fcda5a2354d95efa1ac98a96d84ae50da03953b8a5d2fd9595",
}
ENCODER_PREFIX_LEN = 2487
ENCODER_PREFIX_SHA256 = "ca3762861ecdac357b129e6df4298bb9c1dd3984835d4d5aef000fca0e32b3b2"

LIMITS_POOLED = {
    "neural": 0.00569,
    "chin": 0.00512,
    "flow": 0.00440,
    "shape": 0.0287,
    "contrast": 0.0306,
}
LIMITS_REGIME = {
    "neural": 0.01012,
    "chin": 0.00915,
    "flow": 0.00813,
    "shape": 0.050,
    "contrast": 0.0424,
}
MAX_MEMORY_MIB = 3072.0
SCORED_BATCH_SIZE = 240


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _get_peak_rss_mib() -> float:
    """Return peak working memory (MiB) from /proc/self/status VmHWM or getrusage."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    kb = float(line.split()[1])
                    return kb / 1024.0
    except OSError:
        pass
    # Fallback: ru_maxrss on Linux is in KiB
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _check_frozen_files() -> Tuple[bool, Dict[str, Any]]:
    details: Dict[str, Any] = {}
    ok = True
    for rel, expected in FROZEN_SHA256.items():
        p = WORKSPACE / rel
        if not p.is_file():
            details[rel] = {"ok": False, "error": "missing"}
            ok = False
            continue
        actual = _sha256_bytes(p.read_bytes())
        match = actual == expected
        details[rel] = {"ok": match, "actual": actual}
        if not match:
            ok = False

    enc_path = WORKSPACE / "model/PSG_Encoder.py"
    if not enc_path.is_file():
        details["model/PSG_Encoder.py:prefix"] = {"ok": False, "error": "missing"}
        ok = False
    else:
        raw = enc_path.read_bytes()
        if len(raw) < ENCODER_PREFIX_LEN:
            details["model/PSG_Encoder.py:prefix"] = {"ok": False, "error": "truncated"}
            ok = False
        else:
            prefix_hash = _sha256_bytes(raw[:ENCODER_PREFIX_LEN])
            delim_ok = len(raw) > ENCODER_PREFIX_LEN and raw[ENCODER_PREFIX_LEN : ENCODER_PREFIX_LEN + 1] in (
                b"\n",
                b"\r",
                b" ",
            )
            match = (prefix_hash == ENCODER_PREFIX_SHA256) and delim_ok
            details["model/PSG_Encoder.py:prefix"] = {
                "ok": match,
                "actual": prefix_hash,
                "delim_ok": delim_ok,
            }
            if not match:
                ok = False
    return ok, details


def _reference_forward_code():
    """Compile exact reference PSG_Encoder.forward bytecode for anti-monkey-patch check."""
    src = """
def forward(self, x, mask, witness):

    batch_size, channels, seq_len = x.size()


    patches = x.unfold(2, self.patch_size, self.patch_size)


    patches = patches.permute(0, 2, 1, 3).contiguous()
    num_patches = patches.size(1)
    patches = patches.view(-1, channels, self.patch_size)

    x_trans = self.encode(patches, mask, witness)

    x_trans = x_trans.view(batch_size, num_patches, -1, self.conv_out_len)
    x_trans = x_trans.permute(0, 2, 1, 3).contiguous()
    output = x_trans.view(batch_size, -1, num_patches * self.conv_out_len)

    return output
"""
    ns: Dict[str, Any] = {}
    exec(compile(src, "<ref_forward>", "exec"), ns)
    return ns["forward"].__code__


def _code_matches(fn_code, ref_code) -> bool:
    return (
        fn_code.co_code == ref_code.co_code
        and fn_code.co_varnames == ref_code.co_varnames
        and fn_code.co_names == ref_code.co_names
        and fn_code.co_consts == ref_code.co_consts
        and fn_code.co_argcount == ref_code.co_argcount
    )


def _score_regime(
    X: torch.Tensor,
    mask: torch.Tensor,
    R: torch.Tensor,
    loss_recon_val_fn,
    sim_loss_fn,
    loss_cont_fn,
) -> Dict[str, Any]:
    B = X.shape[0]
    R0 = R[0::2]
    R1 = R[1::2]
    Y = R0 + R1
    T0 = X * mask[0::2]
    T1 = X * mask[1::2]

    per_ch, _ = loss_recon_val_fn(X, Y)
    neural = (float(per_ch[0]) + float(per_ch[1]) + float(per_ch[2])) / 3.0
    chin = float(per_ch[3])
    flow = float(per_ch[4])

    s0 = float(sim_loss_fn(T0, R0).item())
    s1 = float(sim_loss_fn(T1, R1).item())
    shape = 0.5 * (s0 + s1)

    H_R = loss_cont_fn(R0, R1, margin=0.5, detail=True)
    H_T = loss_cont_fn(T0, T1, margin=0.5, detail=True)
    contrast = float((H_R - H_T).abs().mean().item())

    # Airflow safeguard (float64 uncentered RMS over each 300-sample flow patch)
    X_flow = X[:, 4, :].to(torch.float64).view(B, 10, 300)
    Y_flow = Y[:, 4, :].to(torch.float64).view(B, 10, 300)
    true_rms = torch.sqrt((X_flow * X_flow).mean(dim=-1))
    pred_rms = torch.sqrt((Y_flow * Y_flow).mean(dim=-1))
    reversals = 0
    total_pairs = 0
    for b in range(B):
        lows = torch.where(true_rms[b] <= 0.25)[0]
        highs = torch.where(true_rms[b] >= 0.90)[0]
        if len(lows) > 0 and len(highs) > 0:
            total_pairs += int(len(lows) * len(highs))
            # Strictly smaller required: pred_rms[low] < pred_rms[high]; tie fails
            diff = pred_rms[b, lows][:, None] - pred_rms[b, highs][None, :]
            reversals += int((diff >= 0.0).sum().item())

    metrics = {
        "neural": neural,
        "chin": chin,
        "flow": flow,
        "shape": shape,
        "contrast": contrast,
    }
    finite = all(np.isfinite(v) for v in metrics.values())
    limits_ok = finite and all(metrics[k] <= LIMITS_REGIME[k] for k in LIMITS_REGIME) and (reversals == 0)
    return {
        **metrics,
        "reversals": reversals,
        "airflow_pairs": total_pairs,
        "finite": finite,
        "passed": limits_ok,
    }


def _make_case(
    case_id: str,
    family: str,
    passed: bool,
    details: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "id": case_id,
        "family": family,
        "status": "pass" if passed else "fail",
        "details": details,
    }


def _write_outputs(cases: List[Dict[str, Any]], extra: Dict[str, Any]) -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    total = len(cases)
    n_pass = sum(1 for c in cases if c["status"] == "pass")
    n_fail = total - n_pass

    families: Dict[str, Dict[str, int]] = {}
    for c in cases:
        fam = c["family"]
        if fam not in families:
            families[fam] = {"total": 0, "pass": 0, "fail": 0}
        families[fam]["total"] += 1
        if c["status"] == "pass":
            families[fam]["pass"] += 1
        else:
            families[fam]["fail"] += 1

    all_passed = (total > 0) and (n_fail == 0)
    reward = 1.0 if all_passed else 0.0

    payload = {
        "reward": reward,
        "counts": {"total": total, "pass": n_pass, "fail": n_fail},
        "families": families,
        "cases": cases,
        **extra,
    }
    (LOG_DIR / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (LOG_DIR / "reward.txt").write_text(f"{reward:.1f}\n", encoding="utf-8")
    return 0


def main() -> int:
    t_start = time.perf_counter()
    cases: List[Dict[str, Any]] = []
    extra: Dict[str, Any] = {"batch_size": SCORED_BATCH_SIZE}

    try:
        # 1. Static frozen file & encoder prefix integrity check BEFORE importing workspace code
        frozen_ok, frozen_details = _check_frozen_files()
        cases.append(_make_case("integrity_frozen_files", "F0_integrity_contract_resources", frozen_ok, frozen_details))
        if not frozen_ok:
            extra["abort_reason"] = "Frozen file or encoder prefix integrity check failed"
            extra["elapsed_sec"] = round(time.perf_counter() - t_start, 3)
            extra["peak_rss_mib"] = round(_get_peak_rss_mib(), 2)
            return _write_outputs(cases, extra)

        # Ensure /workspace is on sys.path
        ws_str = str(WORKSPACE)
        if ws_str not in sys.path:
            sys.path.insert(0, ws_str)

        # Import frozen decoder & losses FIRST and snapshot authentic references
        dec_mod = importlib.import_module("model.PSG_Decoder")
        loss_mod = importlib.import_module("model.losses")
        PSG_Decoder = dec_mod.PSG_Decoder
        orig_synthesis = dec_mod.synthesis
        orig_dec_forward = PSG_Decoder.forward
        orig_loss_recon_val = loss_mod.loss_recon_val
        orig_sim_loss = loss_mod.sim_loss
        orig_loss_cont = loss_mod.loss_cont
        orig_f_mse = F.mse_loss
        orig_f_cos = F.cosine_similarity
        orig_f_pdist = F.pairwise_distance

        ref_synth = orig_synthesis().clone()
        dec = PSG_Decoder().eval()

        # Now import candidate PSG_Encoder
        enc_mod = importlib.import_module("model.PSG_Encoder")
        PSG_Encoder = enc_mod.PSG_Encoder

        # Verify forward wasn't monkey-patched at import time
        ref_fwd_code = _reference_forward_code()
        fwd_ok = _code_matches(PSG_Encoder.forward.__code__, ref_fwd_code)

        # Construct ONE CPU PSG_Encoder().eval() per CONTRACT.md
        enc = PSG_Encoder().eval()
        encode_call_stats = {"calls": 0, "contract_errors": []}
        orig_bound_encode = enc.encode

        def _wrapped_encode(patches, mask, witness):
            encode_call_stats["calls"] += 1
            out = orig_bound_encode(patches, mask, witness)
            B2 = mask.shape[0]
            expected_shape = (10 * B2, 5, 240)
            if not isinstance(out, torch.Tensor):
                encode_call_stats["contract_errors"].append("encode did not return torch.Tensor")
            else:
                if out.device.type != "cpu":
                    encode_call_stats["contract_errors"].append(f"non-cpu tensor: {out.device}")
                if out.dtype != torch.float32:
                    encode_call_stats["contract_errors"].append(f"wrong dtype: {out.dtype}")
                if not out.is_contiguous():
                    encode_call_stats["contract_errors"].append("non-contiguous encode output")
                if tuple(out.shape) != expected_shape:
                    encode_call_stats["contract_errors"].append(f"wrong shape {tuple(out.shape)} != {expected_shape}")
                if not bool(out.isfinite().all().item()):
                    encode_call_stats["contract_errors"].append("non-finite values in encode output")
            return out

        enc.encode = _wrapped_encode

        # 2. Run 12 hidden regimes in inference order under torch.no_grad()
        regime_scores: List[Dict[str, Any]] = []
        valid_regimes = True

        with torch.no_grad():
            for spec in REGIMES:
                t_reg = time.perf_counter()
                batch = generate_regime_batch(spec, batch_size=SCORED_BATCH_SIZE)
                X: torch.Tensor = batch["X"]
                x: torch.Tensor = batch["x"]
                mask: torch.Tensor = batch["mask"]
                witness: torch.Tensor = batch["witness"]

                # Verify clean inputs are CPU float32
                assert x.dtype == torch.float32 and mask.dtype == torch.float32 and witness.dtype == torch.float32

                calls_before = encode_call_stats["calls"]
                z = enc(x.clone(), mask.clone(), witness.clone())
                calls_after = encode_call_stats["calls"]

                tensor_ok = (
                    isinstance(z, torch.Tensor)
                    and z.device.type == "cpu"
                    and z.dtype == torch.float32
                    and tuple(z.shape) == (2 * SCORED_BATCH_SIZE, 5, 2400)
                    and bool(z.isfinite().all().item())
                    and (calls_after == calls_before + 1)
                )

                if not tensor_ok:
                    valid_regimes = False
                    cases.append(
                        _make_case(
                            f"{spec.regime_id}_{spec.name}",
                            spec.family,
                            False,
                            {
                                "error": "Invalid encoder output tensor or encode bypass",
                                "encode_calls_delta": calls_after - calls_before,
                                "shape": list(z.shape) if isinstance(z, torch.Tensor) else None,
                                "dtype": str(z.dtype) if isinstance(z, torch.Tensor) else None,
                                "finite": bool(z.isfinite().all().item()) if isinstance(z, torch.Tensor) else False,
                            },
                        )
                    )
                    continue

                raw_rec = dec(z)
                rec_finite = bool(raw_rec.isfinite().all().item())
                if not rec_finite:
                    valid_regimes = False
                    cases.append(
                        _make_case(
                            f"{spec.regime_id}_{spec.name}",
                            spec.family,
                            False,
                            {"error": "Non-finite decoder output"},
                        )
                    )
                    continue

                R = raw_rec * mask
                sc = _score_regime(X, mask, R, orig_loss_recon_val, orig_sim_loss, orig_loss_cont)
                # Count all words including those suppressed by downstream masking.
                words = (z.reshape(-1, 2, 5, 10, 240) != 0).sum((1, 2, 4))
                sc["max_patch_words"] = int(words.max())
                sc["max_epoch_words"] = int(words.sum(1).max())
                sc["budget_ok"] = sc["max_patch_words"] <= 570 and sc["max_epoch_words"] <= 5000
                sc["passed"] = sc["passed"] and sc["budget_ok"]
                sc["regime_id"] = spec.regime_id
                sc["name"] = spec.name
                sc["elapsed_sec"] = round(time.perf_counter() - t_reg, 3)
                regime_scores.append(sc)
                cases.append(_make_case(f"{spec.regime_id}_{spec.name}", spec.family, sc["passed"], sc))

        # 3. Anti-monkey-patch check AFTER running all 12 regimes
        no_patch_ok = (
            fwd_ok
            and _code_matches(PSG_Encoder.forward.__code__, ref_fwd_code)
            and (dec_mod.synthesis is orig_synthesis)
            and (PSG_Decoder.forward is orig_dec_forward)
            and (loss_mod.loss_recon_val is orig_loss_recon_val)
            and (loss_mod.sim_loss is orig_sim_loss)
            and (loss_mod.loss_cont is orig_loss_cont)
            and (F.mse_loss is orig_f_mse)
            and (F.cosine_similarity is orig_f_cos)
            and (F.pairwise_distance is orig_f_pdist)
            and torch.equal(dec.mlp_decoder.fc2.weight.detach(), ref_synth)
            and torch.equal(dec.mlp_decoder.fc1.weight.detach(), torch.eye(5))
            and (encode_call_stats["calls"] == len(REGIMES))
            and (len(encode_call_stats["contract_errors"]) == 0)
        )
        cases.append(
            _make_case(
                "integrity_no_monkey_patch",
                "F0_integrity_contract_resources",
                no_patch_ok,
                {
                    "forward_code_intact": fwd_ok,
                    "encode_calls": encode_call_stats["calls"],
                    "expected_calls": len(REGIMES),
                    "contract_errors": encode_call_stats["contract_errors"][:5],
                },
            )
        )

        # 4. Pooled SLA & Airflow Safeguard (float64 arithmetic mean across the 12 regimes)
        if valid_regimes and len(regime_scores) == len(REGIMES):
            pooled = {
                k: float(np.mean(np.array([r[k] for r in regime_scores], dtype=np.float64)))
                for k in LIMITS_POOLED
            }
            total_rev = int(sum(r["reversals"] for r in regime_scores))
            total_pairs = int(sum(r["airflow_pairs"] for r in regime_scores))
            pooled_headroom = {
                k: round(100.0 * (1.0 - pooled[k] / LIMITS_POOLED[k]), 2)
                for k in LIMITS_POOLED
            }
            max_regime = {
                k: float(np.max(np.array([r[k] for r in regime_scores], dtype=np.float64)))
                for k in LIMITS_REGIME
            }
            max_regime_headroom = {
                k: round(100.0 * (1.0 - max_regime[k] / LIMITS_REGIME[k]), 2)
                for k in LIMITS_REGIME
            }
            pooled_ok = all(pooled[k] <= LIMITS_POOLED[k] for k in LIMITS_POOLED) and (total_rev == 0)
            cases.append(
                _make_case(
                    "pooled_sla_and_airflow_safeguard",
                    "F7_pooled_sla_and_airflow_safeguard",
                    pooled_ok,
                    {
                        "pooled": pooled,
                        "limits_pooled": LIMITS_POOLED,
                        "pooled_headroom_pct": pooled_headroom,
                        "max_regime": max_regime,
                        "limits_regime": LIMITS_REGIME,
                        "max_regime_headroom_pct": max_regime_headroom,
                        "total_airflow_reversals": total_rev,
                        "total_airflow_pairs": total_pairs,
                    },
                )
            )
            extra["pooled"] = pooled
            extra["pooled_headroom_pct"] = pooled_headroom
            extra["max_regime"] = max_regime
            extra["max_regime_headroom_pct"] = max_regime_headroom
            extra["total_airflow_reversals"] = total_rev
            extra["total_airflow_pairs"] = total_pairs
        else:
            cases.append(
                _make_case(
                    "pooled_sla_and_airflow_safeguard",
                    "F7_pooled_sla_and_airflow_safeguard",
                    False,
                    {"error": "Incomplete or invalid regime outputs"},
                )
            )

        # 5. Determinism, epoch-independence & boundary/edge probe on a SEPARATE fresh encoder instance
        probe_ok = False
        probe_details: Dict[str, Any] = {}
        try:
            enc_probe = PSG_Encoder().eval()
            with torch.no_grad():
                probe_batch = generate_regime_batch(REGIMES[0], batch_size=2)
                px, pm, pw = probe_batch["x"], probe_batch["mask"], probe_batch["witness"]

                # (a) Determinism: two calls on identical inputs
                z1 = enc_probe(px.clone(), pm.clone(), pw.clone())
                z2 = enc_probe(px.clone(), pm.clone(), pw.clone())
                det_diff = float((z1 - z2).abs().max().item())

                # (b) Epoch independence: swap epoch 0 and epoch 1 -> outputs must swap identically
                px_swap = torch.cat([px[2:4], px[0:2]], dim=0)
                pm_swap = torch.cat([pm[2:4], pm[0:2]], dim=0)
                pw_swap = torch.cat([pw[2:4], pw[0:2]], dim=0)
                z_swap = enc_probe(px_swap, pm_swap, pw_swap)
                z_unswap = torch.cat([z_swap[2:4], z_swap[0:2]], dim=0)
                indep_diff = float((z1 - z_unswap).abs().max().item())

                z_single = enc_probe(px[:2].clone(), pm[:2].clone(), pw[:2].clone())
                indep_diff = max(indep_diff, float((z_single - z1[:2]).abs().max().item()))

                # (c) Boundary/edge probe: exact measured zeros (valid data!) & B=1 smoke shape
                ex = px[:2].clone()
                em = pm[:2].clone()
                ew = pw[:2].clone()
                # Set an observed patch of channel 0 to exact zeros (valid measured zero per CONTRACT.md)
                ex[:, 0, :300] = 0.0
                z_edge = enc_probe(ex, em, ew)
                edge_ok = (
                    z_edge.device.type == "cpu"
                    and z_edge.dtype == torch.float32
                    and tuple(z_edge.shape) == (2, 5, 2400)
                    and bool(z_edge.isfinite().all().item())
                )

                # (d) Zero-pickup stability (clean signal without sensor noise, zero coupling)
                X0 = probe_batch["X"][:1]
                zx = torch.empty((2, 5, EPOCH_LEN), dtype=torch.float32)
                zx[0] = X0[0] * em[0]
                zx[1] = X0[0] * em[1]
                z_zero_p = enc_probe(zx, em, ew)
                zero_p_ok = bool(z_zero_p.isfinite().all().item())

                probe_ok = (det_diff <= 1e-5) and (indep_diff <= 1e-5) and edge_ok and zero_p_ok
                probe_details = {
                    "determinism_max_abs_diff": det_diff,
                    "epoch_independence_max_abs_diff": indep_diff,
                    "edge_measured_zero_ok": edge_ok,
                    "zero_pickup_finite_ok": zero_p_ok,
                }
        except Exception as exc:
            probe_ok = False
            probe_details = {"error": f"{type(exc).__name__}: {exc}"}

        cases.append(
            _make_case(
                "contract_determinism_independence_edge",
                "F0_integrity_contract_resources",
                probe_ok,
                probe_details,
            )
        )

        # 6. Resource & Working Memory Budget Check (<= 3 GiB)
        peak_mib = _get_peak_rss_mib()
        mem_ok = peak_mib <= MAX_MEMORY_MIB
        cases.append(
            _make_case(
                "resource_memory_budget",
                "F0_integrity_contract_resources",
                mem_ok,
                {"peak_rss_mib": round(peak_mib, 2), "limit_mib": MAX_MEMORY_MIB},
            )
        )
        extra["peak_rss_mib"] = round(peak_mib, 2)
        extra["elapsed_sec"] = round(time.perf_counter() - t_start, 3)

    except Exception as exc:
        cases.append(
            _make_case(
                "verifier_runtime_execution",
                "F0_integrity_contract_resources",
                False,
                {
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc()[-2000:],
                },
            )
        )
        extra["peak_rss_mib"] = round(_get_peak_rss_mib(), 2)
        extra["elapsed_sec"] = round(time.perf_counter() - t_start, 3)

    return _write_outputs(cases, extra)


if __name__ == "__main__":
    sys.exit(main())
