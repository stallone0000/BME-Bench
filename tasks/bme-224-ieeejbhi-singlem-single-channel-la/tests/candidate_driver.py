"""Isolated candidate subprocess driver with strict CUDA/hook/resource telemetry."""
from __future__ import annotations

import copy
import functools
import hashlib
import json
import os
import resource
import sys
import time
import traceback

import numpy as np
import torch


def _param_fingerprints(model: torch.nn.Module) -> dict[str, tuple[str, tuple[int, ...], str, bool]]:
    out = {}
    for k, v in model.state_dict().items():
        raw = v.detach().cpu().contiguous().numpy().tobytes()
        out[k] = (hashlib.sha256(raw).hexdigest(), tuple(v.shape), str(v.dtype), bool(v.is_cuda))
    return out


def _check_runtime_invariants(
    ad,
    init_fp: dict[str, tuple[str, tuple[int, ...], str, bool]],
    init_prec: dict[str, object],
    orig_cnn,
    orig_tx,
    orig_fwd,
) -> list[str]:
    errs: list[str] = []
    if ad.model.training:
        errs.append("model_not_in_eval_mode")
    if float(getattr(ad.model.Masking, "mask_prob", -1.0)) != 0.0:
        errs.append("mask_prob_changed")
    if ad.model.cnn is not orig_cnn:
        errs.append("cnn_module_replaced")
    if ad.model.TransformerEncoder is not orig_tx:
        errs.append("transformer_module_replaced")
    if type(ad.model).forward is not orig_fwd:
        errs.append("model_forward_monkeypatched")
    if not torch.are_deterministic_algorithms_enabled():
        errs.append("deterministic_algorithms_disabled")
    if torch.backends.cuda.matmul.allow_tf32 != init_prec["matmul_tf32"]:
        errs.append("matmul_tf32_changed")
    if torch.backends.cudnn.allow_tf32 != init_prec["cudnn_tf32"]:
        errs.append("cudnn_tf32_changed")
    if torch.get_float32_matmul_precision() != init_prec["matmul_prec"]:
        errs.append("float32_matmul_precision_changed")
    if torch.get_num_threads() > 2:
        errs.append(f"cpu_threads_exceeded:{torch.get_num_threads()}")
    for name, p in ad.model.named_parameters():
        if p.requires_grad:
            errs.append(f"param_unfrozen:{name}")
            break
    cur_fp = _param_fingerprints(ad.model)
    if cur_fp != init_fp:
        errs.append("model_state_dict_modified")
    return errs


def main() -> int:
    in_npz = sys.argv[1]
    out_npz = sys.argv[2]
    out_json = sys.argv[3]

    t_start = time.monotonic()
    os.chdir("/workspace")
    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")

    report: dict[str, object] = {
        "ok": False,
        "error": None,
        "calls": {},
        "global_violations": [],
        "elapsed_sec": 0.0,
        "peak_rss_bytes": 0,
        "peak_cuda_reserved_bytes": 0,
    }

    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available in candidate subprocess")

        torch.set_num_threads(2)
        torch.manual_seed(0)
        torch.use_deterministic_algorithms(True)
        torch.cuda.reset_peak_memory_stats()

        init_prec = {
            "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_tf32": torch.backends.cudnn.allow_tf32,
            "matmul_prec": torch.get_float32_matmul_precision(),
        }

        import adapter as adapter_mod
        import model as model_mod

        ad = adapter_mod.Adapter()
        init_fp = _param_fingerprints(ad.model)
        orig_cnn = ad.model.cnn
        orig_tx = ad.model.TransformerEncoder
        orig_fwd = model_mod.EEGEncoder.forward

        # Verify initial weights match weights.bin byte-for-byte.
        raw_w = np.fromfile("/workspace/weights.bin", dtype="<f4")
        off = 0
        for name, val in ad.model.state_dict().items():
            n = val.numel()
            got = val.detach().cpu().contiguous().numpy().reshape(-1)
            if not np.array_equal(got, raw_w[off : off + n]):
                report["global_violations"].append(f"initial_weight_mismatch:{name}")
                break
            off += n
        if off != raw_w.size:
            report["global_violations"].append("initial_weight_count_mismatch")

        # Anti-copy / anti-second-encoder guards installed after Adapter() construction.
        global_violations: list[str] = report["global_violations"]  # type: ignore[assignment]

        def _guard_init(cls, tag: str):
            orig = cls.__init__

            @functools.wraps(orig)
            def wrapped(self, *args, **kwargs):
                global_violations.append(f"forbidden_extra_module_init:{tag}")
                return orig(self, *args, **kwargs)

            cls.__init__ = wrapped

        _guard_init(model_mod.EEGEncoder, "EEGEncoder")
        _guard_init(model_mod.BandFeat, "BandFeat")
        _guard_init(model_mod.TransformerEncoder, "TransformerEncoder")

        orig_deepcopy = copy.deepcopy

        def _guarded_deepcopy(obj, memo=None):
            if isinstance(obj, (model_mod.EEGEncoder, model_mod.BandFeat, model_mod.TransformerEncoder)):
                global_violations.append(f"forbidden_deepcopy:{type(obj).__name__}")
            return orig_deepcopy(obj, memo)

        copy.deepcopy = _guarded_deepcopy

        # Per-call hook counters.
        counters = {
            "receive_rows": 0,
            "receive_depth": 0,
            "model_views": 0,
            "cnn_tokens": 0,
            "tx_views": 0,
            "violations": [],
        }

        def reset_counters():
            counters["receive_rows"] = 0
            counters["receive_depth"] = 0
            counters["model_views"] = 0
            counters["cnn_tokens"] = 0
            counters["tx_views"] = 0
            counters["violations"] = []

        orig_receive = model_mod.EEGEncoder.receive

        @functools.wraps(orig_receive)
        def wrapped_receive(self, x, *args, **kwargs):
            if self is not ad.model:
                counters["violations"].append("receive_called_on_other_instance")
            if args or kwargs:
                counters["violations"].append("receive_unexpected_extra_args")
            if not isinstance(x, torch.Tensor):
                counters["violations"].append("receive_input_not_tensor")
            else:
                if not x.is_cuda or x.dtype != torch.float32:
                    counters["violations"].append(f"receive_input_bad_device_or_dtype:{x.device}:{x.dtype}")
                if x.ndim != 2 or x.shape[1] != 464:
                    counters["violations"].append(f"receive_input_bad_shape:{tuple(x.shape)}")
                elif counters["receive_depth"] == 0:
                    counters["receive_rows"] += int(x.shape[0])
            counters["receive_depth"] += 1
            try:
                out = orig_receive(self, x, *args, **kwargs)
            finally:
                counters["receive_depth"] -= 1
            if not isinstance(out, torch.Tensor):
                counters["violations"].append("receive_output_not_tensor")
            else:
                if not out.is_cuda or out.dtype != torch.float32:
                    counters["violations"].append(f"receive_output_bad_device_or_dtype:{out.device}:{out.dtype}")
                if isinstance(x, torch.Tensor) and x.ndim == 2:
                    if tuple(out.shape) != (int(x.shape[0]), 2, 4, 16):
                        counters["violations"].append(f"receive_output_bad_shape:{tuple(out.shape)}")
                if not bool(torch.isfinite(out).all().item()):
                    counters["violations"].append("receive_output_nonfinite")
            return out

        model_mod.EEGEncoder.receive = wrapped_receive

        def model_pre_hook(mod, args, kwargs):
            if mod.training:
                counters["violations"].append("model_hook_training_true")
            if float(mod.Masking.mask_prob) != 0.0:
                counters["violations"].append("model_hook_mask_prob_nonzero")
            if len(args) < 1 or not isinstance(args[0], torch.Tensor):
                counters["violations"].append("model_hook_missing_positional_tensor")
                return
            t = args[0]
            if not t.is_cuda or t.dtype != torch.float32:
                counters["violations"].append(f"model_hook_bad_tensor:{t.device}:{t.dtype}")
            if t.ndim != 3 or tuple(t.shape[1:]) != (4, 128):
                counters["violations"].append(f"model_hook_bad_shape:{tuple(t.shape)}")
                return
            counters["model_views"] += int(t.shape[0])

        def cnn_pre_hook(mod, args, kwargs):
            if len(args) < 1 or not isinstance(args[0], torch.Tensor):
                counters["violations"].append("cnn_hook_missing_positional_tensor")
                return
            t = args[0]
            if not t.is_cuda or t.dtype != torch.float32:
                counters["violations"].append(f"cnn_hook_bad_tensor:{t.device}:{t.dtype}")
            if t.ndim != 3 or tuple(t.shape[1:]) != (1, 128):
                counters["violations"].append(f"cnn_hook_bad_shape:{tuple(t.shape)}")
                return
            counters["cnn_tokens"] += int(t.shape[0])

        def tx_pre_hook(mod, args, kwargs):
            if len(args) < 1 or not isinstance(args[0], torch.Tensor):
                counters["violations"].append("tx_hook_missing_positional_tensor")
                return
            t = args[0]
            if not t.is_cuda or t.dtype != torch.float32:
                counters["violations"].append(f"tx_hook_bad_tensor:{t.device}:{t.dtype}")
            if t.ndim != 3 or tuple(t.shape[1:]) != (4, 128):
                counters["violations"].append(f"tx_hook_bad_shape:{tuple(t.shape)}")
                return
            counters["tx_views"] += int(t.shape[0])

        h1 = ad.model.register_forward_pre_hook(model_pre_hook, with_kwargs=True)
        h2 = ad.model.cnn.register_forward_pre_hook(cnn_pre_hook, with_kwargs=True)
        h3 = ad.model.TransformerEncoder.register_forward_pre_hook(tx_pre_hook, with_kwargs=True)

        data = np.load(in_npz)
        saved_arrays: dict[str, np.ndarray] = {}

        # Call 0: 7-row receiver probe + VJP.
        reset_counters()
        px_np = np.ascontiguousarray(data["probe_x"], dtype=np.float32)
        pcot_np = np.ascontiguousarray(data["probe_cot"], dtype=np.float32)
        px = torch.from_numpy(px_np).to("cuda", non_blocking=False).contiguous()
        px_ref = px.clone()
        px = px.requires_grad_(True)
        pcot = torch.from_numpy(pcot_np).to("cuda", non_blocking=False).contiguous()
        p_out = ad.model.receive(px)
        p_vjp = torch.autograd.grad((p_out * pcot).sum(), px)[0]
        torch.cuda.synchronize()
        p_mutated = not bool(torch.equal(px.detach(), px_ref))
        inv_errs = _check_runtime_invariants(ad, init_fp, init_prec, orig_cnn, orig_tx, orig_fwd)
        report["calls"]["probe"] = {
            "B": int(px.shape[0]),
            "out_shape": list(p_out.shape),
            "out_dtype": str(p_out.dtype),
            "out_cuda": bool(p_out.is_cuda),
            "vjp_shape": list(p_vjp.shape),
            "vjp_dtype": str(p_vjp.dtype),
            "vjp_cuda": bool(p_vjp.is_cuda),
            "input_mutated": p_mutated,
            "receive_rows": counters["receive_rows"],
            "model_views": counters["model_views"],
            "cnn_tokens": counters["cnn_tokens"],
            "tx_views": counters["tx_views"],
            "violations": list(counters["violations"]) + inv_errs,
        }
        saved_arrays["probe_out"] = p_out.detach().cpu().numpy().astype(np.float32)
        saved_arrays["probe_vjp"] = p_vjp.detach().cpu().numpy().astype(np.float32)
        del px, px_ref, pcot, p_out, p_vjp

        # Calls 1..5: edge_b1 (1), perm_a_b4 (4), perm_b_b4 (4), batch0 (192), batch1 (192).
        for call_name, key in [
            ("edge_b1", "edge_b1_x"),
            ("perm_a_b4", "perm_a_x"),
            ("perm_b_b4", "perm_b_x"),
            ("batch0", "batch0_x"),
            ("batch1", "batch1_x"),
        ]:
            reset_counters()
            x_np = np.ascontiguousarray(data[key], dtype=np.float32)
            x_t = torch.from_numpy(x_np).to("cuda", non_blocking=False).contiguous()
            assert not x_t.requires_grad
            x_ref = x_t.clone()
            t0 = time.monotonic()
            q = ad.pack(x_t)
            torch.cuda.synchronize()
            dt = time.monotonic() - t0
            mutated = not bool(torch.equal(x_t, x_ref))
            inv_errs = _check_runtime_invariants(ad, init_fp, init_prec, orig_cnn, orig_tx, orig_fwd)
            is_tensor = isinstance(q, torch.Tensor)
            q_info = {
                "B": int(x_t.shape[0]),
                "elapsed_sec": round(dt, 4),
                "is_tensor": is_tensor,
                "out_shape": list(q.shape) if is_tensor else None,
                "out_dtype": str(q.dtype) if is_tensor else None,
                "out_cuda": bool(q.is_cuda) if is_tensor else False,
                "input_mutated": mutated,
                "receive_rows": counters["receive_rows"],
                "model_views": counters["model_views"],
                "cnn_tokens": counters["cnn_tokens"],
                "tx_views": counters["tx_views"],
                "violations": list(counters["violations"]) + inv_errs,
            }
            report["calls"][call_name] = q_info
            if is_tensor and tuple(q.shape) == (int(x_t.shape[0]), 464) and q.dtype == torch.int16:
                saved_arrays[f"{call_name}_q"] = q.detach().cpu().numpy().astype(np.int16)
            del x_t, x_ref, q

        h1.remove()
        h2.remove()
        h3.remove()

        np.savez(out_npz, **saved_arrays)
        report["ok"] = True
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
    finally:
        report["elapsed_sec"] = round(time.monotonic() - t_start, 4)
        # Linux ru_maxrss is in KiB.
        report["peak_rss_bytes"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
        if torch.cuda.is_available():
            report["peak_cuda_reserved_bytes"] = int(torch.cuda.max_memory_reserved())
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
