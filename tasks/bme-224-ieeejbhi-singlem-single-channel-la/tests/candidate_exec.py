"""Isolated child-process runner for candidate EEGEncoder.receive and Adapter.pack."""
from __future__ import annotations

import argparse
import functools
import json
import os
import resource
import sys
import time
import numpy as np
import torch


def _snapshot_weights(model: torch.nn.Module) -> bytes:
    chunks = []
    with torch.no_grad():
        for p in model.state_dict().values():
            chunks.append(p.detach().cpu().contiguous().numpy().astype("<f4", copy=False).tobytes())
    return b"".join(chunks)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--out-npz", required=True)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    os.chdir(args.workspace)
    if args.workspace not in sys.path:
        sys.path.insert(0, args.workspace)

    telemetry: dict = {
        "ok": False,
        "error": None,
        "stage_errors": {},
    }

    try:
        torch.manual_seed(0)
        torch.use_deterministic_algorithms(True)
        init_settings = {
            "deterministic": bool(torch.are_deterministic_algorithms_enabled()),
            "default_dtype": str(torch.get_default_dtype()),
            "num_threads": int(torch.get_num_threads()),
            "allow_tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
            "allow_tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
        }
        telemetry["init_settings"] = init_settings

        import adapter as cand_adapter

        inst = cand_adapter.Adapter()
        model = inst.model

        # Verify model initialization against CONTRACT.md
        raw_weights = open(os.path.join(args.workspace, "weights.bin"), "rb").read()
        init_state = {
            "is_eval": bool(not model.training),
            "mask_prob_zero": bool(getattr(model.Masking, "mask_prob", None) == 0.0),
            "all_params_cuda": bool(all(p.is_cuda for p in model.parameters())),
            "all_params_fp32": bool(all(p.dtype == torch.float32 for p in model.parameters())),
            "all_params_frozen": bool(all(not p.requires_grad for p in model.parameters())),
            "weights_exact_match": bool(_snapshot_weights(model) == raw_weights),
        }
        telemetry["init_model_state"] = init_state

        # Attach forward hooks on frozen model + submodules and spy wrapper on receive
        counters = {
            "receive_calls": 0,
            "receive_cuda_rows": 0,
            "model_fwd_calls": 0,
            "model_fwd_views": 0,
            "model_fwd_nonpos_or_bad": 0,
            "cnn_cuda_calls": 0,
            "tx_cuda_calls": 0,
        }

        def reset_counters():
            for k in counters:
                counters[k] = 0

        def model_hook(_mod, inputs, _out):
            if len(inputs) >= 1 and isinstance(inputs[0], torch.Tensor):
                t = inputs[0]
                if t.is_cuda and t.dtype == torch.float32 and t.ndim == 3 and tuple(t.shape[1:]) == (4, 128):
                    counters["model_fwd_calls"] += 1
                    counters["model_fwd_views"] += int(t.shape[0])
                    return
            counters["model_fwd_nonpos_or_bad"] += 1

        def cnn_hook(_mod, inputs, _out):
            if len(inputs) >= 1 and isinstance(inputs[0], torch.Tensor) and inputs[0].is_cuda:
                counters["cnn_cuda_calls"] += 1

        def tx_hook(_mod, inputs, _out):
            if len(inputs) >= 1 and isinstance(inputs[0], torch.Tensor) and inputs[0].is_cuda:
                counters["tx_cuda_calls"] += 1

        h_model = model.register_forward_hook(model_hook)
        h_cnn = model.cnn.register_forward_hook(cnn_hook)
        h_tx = model.TransformerEncoder.register_forward_hook(tx_hook)

        model_cls = type(model)
        orig_receive = model_cls.receive

        @functools.wraps(orig_receive)
        def spied_receive(self_m, x, *r_args, **r_kwargs):
            if self_m is model:
                counters["receive_calls"] += 1
                if isinstance(x, torch.Tensor) and x.is_cuda and x.dtype == torch.float32 and x.ndim == 2 and x.shape[1] == 464:
                    counters["receive_cuda_rows"] += int(x.shape[0])
            return orig_receive(self_m, x, *r_args, **r_kwargs)

        model_cls.receive = spied_receive

        data = np.load(args.inputs)
        out_arrays: dict[str, np.ndarray] = {}

        # Stage 1: 7-row differentiable receiver + VJP probe
        reset_counters()
        x_probe_np = data["x_probe"]
        cot_np = data["cotangent"]
        x_probe_orig = torch.from_numpy(x_probe_np).cuda()
        x_probe = x_probe_orig.clone().requires_grad_(True)
        cot = torch.from_numpy(cot_np).cuda()

        t0 = time.perf_counter()
        f_probe = model.receive(x_probe)
        torch.cuda.synchronize()
        probe_valid_tensor = bool(
            isinstance(f_probe, torch.Tensor)
            and f_probe.is_cuda
            and f_probe.dtype == torch.float32
            and tuple(f_probe.shape) == (7, 2, 4, 16)
            and bool(torch.isfinite(f_probe).all().item())
        )
        vjp_ok = False
        if probe_valid_tensor:
            vjp = torch.autograd.grad((f_probe * cot).sum(), x_probe, allow_unused=False)[0]
            torch.cuda.synchronize()
            vjp_ok = bool(
                isinstance(vjp, torch.Tensor)
                and vjp.is_cuda
                and vjp.dtype == torch.float32
                and tuple(vjp.shape) == (7, 464)
                and bool(torch.isfinite(vjp).all().item())
            )
            out_arrays["f_probe"] = f_probe.detach().cpu().numpy()
            if vjp_ok:
                out_arrays["vjp_probe"] = vjp.detach().cpu().numpy()
        probe_sec = time.perf_counter() - t0
        telemetry["probe"] = {
            "valid_tensor": probe_valid_tensor,
            "vjp_valid_tensor": vjp_ok,
            "input_unmutated": bool(torch.equal(x_probe.detach(), x_probe_orig)),
            "params_no_grad": bool(all(p.grad is None and not p.requires_grad for p in model.parameters())),
            "counters": dict(counters),
            "elapsed_sec": probe_sec,
        }

        # Stage 2: Small-batch, permutation, and boundary/edge probes
        def run_pack_case(arr_np: np.ndarray, key: str) -> dict:
            reset_counters()
            x_orig = torch.from_numpy(np.ascontiguousarray(arr_np)).cuda()
            x_in = x_orig.clone()
            assert not x_in.requires_grad
            ts = time.perf_counter()
            q = inst.pack(x_in)
            torch.cuda.synchronize()
            dt = time.perf_counter() - ts
            valid = bool(
                isinstance(q, torch.Tensor)
                and q.is_cuda
                and q.dtype == torch.int16
                and tuple(q.shape) == tuple(arr_np.shape)
            )
            if valid:
                out_arrays[key] = q.detach().cpu().numpy()
            return {
                "valid_tensor": valid,
                "shape": list(q.shape) if isinstance(q, torch.Tensor) else None,
                "dtype": str(q.dtype) if isinstance(q, torch.Tensor) else None,
                "is_cuda": bool(q.is_cuda) if isinstance(q, torch.Tensor) else False,
                "input_unmutated": bool(torch.equal(x_in, x_orig)),
                "counters": dict(counters),
                "elapsed_sec": dt,
            }

        perm_idx = data["perm_idx"]
        telemetry["small_1"] = run_pack_case(data["small_1"], "q_small_1")
        telemetry["perm_a"] = run_pack_case(data["perm_4"], "q_perm_a")
        telemetry["perm_b"] = run_pack_case(np.ascontiguousarray(data["perm_4"][perm_idx]), "q_perm_b")

        # Separate acquisition batches with independent hard budgets.
        for i, batch in enumerate(np.split(data["x_shuffled"], 2)):
            telemetry[f"quality_{i}"] = run_pack_case(batch, f"q_{i}")
        if all(f"q_{i}" in out_arrays for i in range(2)):
            out_arrays["q_all"] = np.concatenate([out_arrays.pop(f"q_{i}") for i in range(2)])

        # Post-run invariants & resource accounting
        torch.cuda.synchronize()
        post_settings = {
            "deterministic": bool(torch.are_deterministic_algorithms_enabled()),
            "default_dtype": str(torch.get_default_dtype()),
            "num_threads": int(torch.get_num_threads()),
            "allow_tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
            "allow_tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
        }
        post_state = {
            "is_eval": bool(not model.training),
            "mask_prob_zero": bool(getattr(model.Masking, "mask_prob", None) == 0.0),
            "all_params_frozen": bool(all(not p.requires_grad and p.grad is None for p in model.parameters())),
            "weights_exact_match": bool(_snapshot_weights(model) == raw_weights),
        }
        telemetry["post_settings"] = post_settings
        telemetry["post_model_state"] = post_state
        telemetry["resources"] = {
            "cuda_max_memory_reserved_bytes": int(torch.cuda.max_memory_reserved()),
            "cuda_max_memory_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "ru_maxrss_kb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        }

        h_model.remove()
        h_cnn.remove()
        h_tx.remove()
        model_cls.receive = orig_receive

        np.savez(args.out_npz, **out_arrays)
        telemetry["ok"] = True
    except Exception as exc:
        import traceback

        telemetry["ok"] = False
        telemetry["error"] = f"{type(exc).__name__}: {exc}"
        telemetry["traceback"] = traceback.format_exc()

    with open(args.out_json, "w", encoding="utf-8") as fh:
        json.dump(telemetry, fh, indent=2)
    return 0 if telemetry["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
