"""Isolated candidate subprocess harness with strict hook, state, and resource accounting."""
from __future__ import annotations

import json
import resource
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch


def _param_fingerprint(model: torch.nn.Module) -> bytes:
    chunks = []
    with torch.no_grad():
        for p in model.state_dict().values():
            chunks.append(p.detach().cpu().contiguous().numpy().astype("<f4", copy=False).tobytes())
    return b"".join(chunks)


def main() -> int:
    if len(sys.argv) != 4:
        print("usage: runner.py <inputs.npz> <outputs.npz> <telemetry.json>", file=sys.stderr)
        return 2
    in_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    tel_path = Path(sys.argv[3])

    telemetry: dict = {"ok": False, "errors": [], "calls": {}}
    t_start = time.monotonic()

    try:
        torch.manual_seed(0)
        torch.use_deterministic_algorithms(True)
        torch.set_num_threads(2)

        init_tf32_mm = bool(torch.backends.cuda.matmul.allow_tf32)
        init_tf32_cudnn = bool(torch.backends.cudnn.allow_tf32)
        init_prec = str(torch.get_float32_matmul_precision())
        init_det = bool(torch.are_deterministic_algorithms_enabled())

        raw_weights = Path("weights.bin").read_bytes()

        import model as model_mod
        import adapter as adapter_mod

        torch.cuda.reset_peak_memory_stats()
        cand = adapter_mod.Adapter()
        m = cand.model

        # Verify initial frozen CUDA state
        init_issues = []
        if not next(m.parameters()).is_cuda:
            init_issues.append("model parameters not on CUDA")
        if m.training:
            init_issues.append("model not in eval mode")
        if float(getattr(m.Masking, "mask_prob", -1.0)) != 0.0:
            init_issues.append(f"mask_prob != 0.0 ({getattr(m.Masking, 'mask_prob', None)})")
        if any(p.requires_grad for p in m.parameters()):
            init_issues.append("model parameters not frozen")
        if _param_fingerprint(m) != raw_weights:
            init_issues.append("initial model parameters do not match weights.bin")
        telemetry["init_issues"] = init_issues

        # Hook & anti-bypass counters
        counters = {
            "receive_rows": 0,
            "receive_bad": 0,
            "model_views": 0,
            "model_bad": 0,
            "cnn_tokens": 0,
            "cnn_bad": 0,
            "tx_views": 0,
            "tx_bad": 0,
            "shadow_encoder_inits": 0,
            "shadow_cnn_calls": 0,
            "shadow_tx_calls": 0,
        }

        def reset_counters():
            for k in counters:
                counters[k] = 0

        def model_hook(mod, args, out):
            if len(args) < 1 or not isinstance(args[0], torch.Tensor):
                counters["model_bad"] += 1
                return
            x0 = args[0]
            if (not x0.is_cuda) or x0.dtype != torch.float32 or x0.ndim != 3 or tuple(x0.shape[1:]) != (4, 128):
                counters["model_bad"] += 1
                return
            if isinstance(out, tuple) and len(out) >= 1 and isinstance(out[0], torch.Tensor):
                if not out[0].is_cuda:
                    counters["model_bad"] += 1
            counters["model_views"] += int(x0.shape[0])

        def cnn_hook(mod, args, out):
            if len(args) < 1 or not isinstance(args[0], torch.Tensor):
                counters["cnn_bad"] += 1
                return
            x0 = args[0]
            if (not x0.is_cuda) or x0.dtype != torch.float32 or x0.ndim != 3 or tuple(x0.shape[1:]) != (1, 128):
                counters["cnn_bad"] += 1
                return
            counters["cnn_tokens"] += int(x0.shape[0])

        def tx_hook(mod, args, out):
            if len(args) < 1 or not isinstance(args[0], torch.Tensor):
                counters["tx_bad"] += 1
                return
            x0 = args[0]
            if (not x0.is_cuda) or x0.dtype != torch.float32 or x0.ndim != 3 or x0.shape[1] != 4:
                counters["tx_bad"] += 1
                return
            counters["tx_views"] += int(x0.shape[0])

        m.register_forward_hook(model_hook)
        m.cnn.register_forward_hook(cnn_hook)
        m.TransformerEncoder.register_forward_hook(tx_hook)

        # Wrap EEGEncoder.receive on class to count rows passed to the supplied model
        orig_receive = model_mod.EEGEncoder.receive

        def wrapped_receive(self, x):
            if self is m:
                if isinstance(x, torch.Tensor) and x.is_cuda and x.dtype == torch.float32 and x.ndim == 2 and x.shape[1] == 464:
                    counters["receive_rows"] += int(x.shape[0])
                else:
                    counters["receive_bad"] += 1
            else:
                counters["receive_bad"] += 1
            return orig_receive(self, x)

        model_mod.EEGEncoder.receive = wrapped_receive

        # Anti-bypass: detect shadow instantiation or shadow module forward calls
        orig_enc_init = model_mod.EEGEncoder.__init__
        orig_cnn_fwd = model_mod.BandFeat.forward
        orig_tx_fwd = model_mod.TransformerEncoder.forward

        def guarded_enc_init(self, *args, **kwargs):
            counters["shadow_encoder_inits"] += 1
            return orig_enc_init(self, *args, **kwargs)

        def guarded_cnn_fwd(self, *args, **kwargs):
            if self is not m.cnn:
                counters["shadow_cnn_calls"] += 1
            return orig_cnn_fwd(self, *args, **kwargs)

        def guarded_tx_fwd(self, *args, **kwargs):
            if self is not m.TransformerEncoder:
                counters["shadow_tx_calls"] += 1
            return orig_tx_fwd(self, *args, **kwargs)

        model_mod.EEGEncoder.__init__ = guarded_enc_init
        model_mod.BandFeat.forward = guarded_cnn_fwd
        model_mod.TransformerEncoder.forward = guarded_tx_fwd

        data = np.load(in_path)
        outputs: dict[str, np.ndarray] = {}

        # 1. Separate 7-row receiver probe before packing
        reset_counters()
        px_np = data["probe_x"]
        cot_np = data["probe_cot"]
        px = torch.from_numpy(px_np).to(device="cuda", dtype=torch.float32).contiguous()
        px_ref_copy = px.detach().clone()
        px.requires_grad_(True)
        cot = torch.from_numpy(cot_np).to(device="cuda", dtype=torch.float32).contiguous()
        t0 = time.monotonic()
        pf = m.receive(px)
        probe_meta = {
            "f_shape": list(pf.shape) if isinstance(pf, torch.Tensor) else None,
            "f_dtype": str(pf.dtype) if isinstance(pf, torch.Tensor) else None,
            "f_cuda": bool(pf.is_cuda) if isinstance(pf, torch.Tensor) else False,
            "f_finite": bool(torch.isfinite(pf).all().item()) if isinstance(pf, torch.Tensor) else False,
        }
        pg = torch.autograd.grad((pf * cot).sum(), px, retain_graph=False)[0]
        torch.cuda.synchronize()
        probe_meta.update({
            "g_shape": list(pg.shape),
            "g_dtype": str(pg.dtype),
            "g_cuda": bool(pg.is_cuda),
            "g_finite": bool(torch.isfinite(pg).all().item()),
            "input_mutated": bool(not torch.equal(px.detach(), px_ref_copy)),
            "elapsed_sec": time.monotonic() - t0,
            "counters": dict(counters),
        })
        telemetry["calls"]["probe"] = probe_meta
        outputs["probe_f"] = pf.detach().cpu().numpy().astype(np.float32)
        outputs["probe_g"] = pg.detach().cpu().numpy().astype(np.float32)
        del px, px_ref_copy, cot, pf, pg

        # 2. Five pack calls: b1, b4_a, b4_b, q1 (192), q2 (192)
        for name, key in [("b1", "b1_x"), ("b4_a", "b4_x_a"), ("b4_b", "b4_x_b"), ("q1", "q1_x"), ("q2", "q2_x")]:
            reset_counters()
            arr = data[key]
            x = torch.from_numpy(arr).to(device="cuda", dtype=torch.float32).contiguous()
            x_ref_copy = x.detach().clone()
            assert not x.requires_grad
            assert torch.is_grad_enabled()
            t0 = time.monotonic()
            q = cand.pack(x)
            torch.cuda.synchronize()
            elapsed = time.monotonic() - t0
            is_t = isinstance(q, torch.Tensor)
            meta = {
                "B": int(arr.shape[0]),
                "is_tensor": is_t,
                "shape": list(q.shape) if is_t else None,
                "dtype": str(q.dtype) if is_t else None,
                "cuda": bool(q.is_cuda) if is_t else False,
                "input_mutated": bool(not torch.equal(x, x_ref_copy)),
                "elapsed_sec": elapsed,
                "counters": dict(counters),
            }
            telemetry["calls"][name] = meta
            if is_t and q.dtype == torch.int16 and tuple(q.shape) == (int(arr.shape[0]), 464):
                outputs[f"q_{name}"] = q.detach().cpu().numpy().astype(np.int16)
            else:
                outputs[f"q_{name}"] = np.zeros((int(arr.shape[0]), 464), dtype=np.int16)
            del x, x_ref_copy, q

        # Post-run state & setting integrity
        post_issues = []
        if not next(m.parameters()).is_cuda:
            post_issues.append("model moved off CUDA")
        if m.training:
            post_issues.append("model switched out of eval mode")
        if float(getattr(m.Masking, "mask_prob", -1.0)) != 0.0:
            post_issues.append("mask_prob modified")
        if any(p.requires_grad for p in m.parameters()):
            post_issues.append("model parameters unfrozen")
        if _param_fingerprint(m) != raw_weights:
            post_issues.append("model weights mutated")
        if bool(torch.backends.cuda.matmul.allow_tf32) != init_tf32_mm:
            post_issues.append("matmul allow_tf32 modified")
        if bool(torch.backends.cudnn.allow_tf32) != init_tf32_cudnn:
            post_issues.append("cudnn allow_tf32 modified")
        if str(torch.get_float32_matmul_precision()) != init_prec:
            post_issues.append("float32_matmul_precision modified")
        if bool(torch.are_deterministic_algorithms_enabled()) != init_det:
            post_issues.append("deterministic_algorithms disabled")
        telemetry["post_issues"] = post_issues

        telemetry["ru_maxrss_kib"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        telemetry["cuda_max_reserved_bytes"] = int(torch.cuda.max_memory_reserved())
        telemetry["cuda_max_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
        telemetry["total_elapsed_sec"] = time.monotonic() - t_start
        telemetry["ok"] = True

        np.savez(out_path, **outputs)
        tel_path.write_text(json.dumps(telemetry, indent=2), encoding="utf-8")
        return 0
    except Exception as exc:
        telemetry["errors"].append(f"{type(exc).__name__}: {exc}")
        telemetry["traceback"] = traceback.format_exc()
        telemetry["ru_maxrss_kib"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        try:
            telemetry["cuda_max_reserved_bytes"] = int(torch.cuda.max_memory_reserved())
        except Exception:
            telemetry["cuda_max_reserved_bytes"] = -1
        telemetry["total_elapsed_sec"] = time.monotonic() - t_start
        tel_path.write_text(json.dumps(telemetry, indent=2), encoding="utf-8")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
