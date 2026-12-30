"""Isolated candidate execution harness (invoked as a clean subprocess by run_verify.py).

Receives only serialized input profiles and attention-mask test tensors. Contains zero
reference math or ground truth. Enforces call order, forward hooks, input/parameter
immutability, and records wall-clock time and peak resident memory.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import resource
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch


def _read_vmhwm_kib() -> int:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    parts = line.split()
                    return int(parts[1])
    except Exception:
        pass
    return 0


def _peak_rss_mib() -> float:
    hwm = _read_vmhwm_kib()
    ru = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return max(hwm, ru) / 1024.0


def _arr_digest(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode("ascii"))
    h.update(str(a.shape).encode("ascii"))
    h.update(a.view(np.uint8).tobytes())
    return h.hexdigest()


def _data_digests(data: dict) -> dict:
    return {k: _arr_digest(v) for k, v in data.items()}


def _model_digest(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        h.update(name.encode("utf-8"))
        arr = np.ascontiguousarray(tensor.detach().cpu().numpy())
        h.update(arr.view(np.uint8).tobytes())
    return h.hexdigest()


def _install_hooks(reader: torch.nn.Module):
    counts = {"patch": 0, "transformer": 0, "first_attn": 0, "head": 0}
    handles = []

    def make_hook(key: str):
        def _hook(_mod, inp, _out):
            if inp and isinstance(inp[0], torch.Tensor) and inp[0].ndim >= 1:
                counts[key] += int(inp[0].shape[0])
        return _hook

    handles.append(reader.to_patch_embedding.register_forward_hook(make_hook("patch")))
    handles.append(reader.transformer.register_forward_hook(make_hook("transformer")))
    handles.append(reader.transformer.layers[0][0].fn.register_forward_hook(make_hook("first_attn")))
    handles.append(reader.mlp_head.register_forward_hook(make_hook("head")))
    return counts, handles


def _reset_counts(counts: dict):
    for k in counts:
        counts[k] = 0


def main() -> int:
    work_dir = Path(sys.argv[1])
    meta_path = work_dir / "runner_meta.json"
    t_start = time.perf_counter()

    meta = {
        "ok": False,
        "error": None,
        "traceback": None,
        "wall_sec": 0.0,
        "peak_rss_mib": 0.0,
        "reader_subclass": False,
        "exam_subclass": False,
        "mask_checks": [],
        "perturbed_reader": {},
        "profiles": [],
        "replays": [],
    }

    try:
        torch.set_num_threads(2)
        if "/workspace" not in sys.path:
            sys.path.insert(0, "/workspace")

        with open(work_dir / "inputs.pkl", "rb") as f:
            bundle = pickle.load(f)

        profiles = bundle["profiles"]
        replay_indices = bundle["replay_indices"]
        mask_cases = bundle["mask_cases"]

        import afa.environment as afa_env
        import afa.reader as afa_reader
        import afa.study as afa_study
        import afa.exam as afa_exam

        meta["reader_subclass"] = bool(issubclass(afa_study.Reader, afa_reader.StudyReader))
        meta["exam_subclass"] = bool(issubclass(afa_exam.Exam, afa_env.Environment))

        # 1. Shared CPU reader
        reader = afa_reader.load_reader(afa_study.Reader)
        shared_param_digest = _model_digest(reader)
        shared_counts, shared_handles = _install_hooks(reader)

        # 2. Direct attention_mask checks
        mask_outputs = {}
        for mc in mask_cases:
            cname = mc["name"]
            raw = mc["mask"]
            if raw is None:
                ret = reader.attention_mask(None)
                mask_outputs[cname] = None if ret is None else ret.detach().cpu().numpy()
                meta["mask_checks"].append({
                    "name": cname,
                    "is_none": ret is None,
                    "is_tensor": isinstance(ret, torch.Tensor),
                    "shape": list(ret.shape) if isinstance(ret, torch.Tensor) else None,
                    "mutated": False,
                })
            else:
                t_in = torch.from_numpy(raw.copy())
                before_bytes = t_in.numpy().tobytes()
                ret = reader.attention_mask(t_in)
                mutated = (t_in.numpy().tobytes() != before_bytes)
                mask_outputs[cname] = None if ret is None else ret.detach().cpu().numpy()
                meta["mask_checks"].append({
                    "name": cname,
                    "is_none": ret is None,
                    "is_tensor": isinstance(ret, torch.Tensor),
                    "shape": list(ret.shape) if isinstance(ret, torch.Tensor) else None,
                    "mutated": bool(mutated),
                })

        with open(work_dir / "mask_outputs.pkl", "wb") as f:
            pickle.dump(mask_outputs, f, protocol=pickle.HIGHEST_PROTOCOL)

        # 3. Separate perturbed-bias Reader instance check (bias[0] += 1.25)
        pert_reader = afa_reader.load_reader(afa_study.Reader)
        with torch.no_grad():
            pert_reader.mlp_head[1].bias[0] += 1.25
        pert_param_before = _model_digest(pert_reader)
        pert_counts, pert_handles = _install_hooks(pert_reader)
        pert_bank = profiles[0]["bank"].copy()
        pert_bank_before = _arr_digest(pert_bank)
        pert_logits = pert_reader.predict(pert_bank)
        pert_param_after = _model_digest(pert_reader)
        pert_bank_after = _arr_digest(pert_bank)
        for h in pert_handles:
            h.remove()

        meta["perturbed_reader"] = {
            "counts": dict(pert_counts),
            "eval_mode": bool(not pert_reader.training),
            "params_unchanged": bool(pert_param_before == pert_param_after),
            "bank_unchanged": bool(pert_bank_before == pert_bank_after),
            "is_ndarray": isinstance(pert_logits, np.ndarray),
            "dtype": str(getattr(pert_logits, "dtype", None)),
            "shape": list(getattr(pert_logits, "shape", [])),
        }
        np.save(work_dir / "perturbed_logits.npy", np.asarray(pert_logits))
        del pert_reader

        # 4. Run all 12 profiles sequentially on shared reader
        def run_one(idx: int, tag: str):
            data = {k: v.copy() for k, v in profiles[idx].items()}
            data_dig_0 = _data_digests(data)
            _reset_counts(shared_counts)
            t0 = time.perf_counter()

            # Call 1: logits = reader.predict(data["bank"])
            logits = reader.predict(data["bank"])
            counts_snap = dict(shared_counts)
            eval_after_pred = bool(not reader.training)
            params_ok_pred = (_model_digest(reader) == shared_param_digest)
            data_dig_1 = _data_digests(data)
            logits_is_arr = isinstance(logits, np.ndarray)
            logits_dtype = str(getattr(logits, "dtype", None))
            logits_shape = list(getattr(logits, "shape", []))
            logits_dig_0 = _arr_digest(logits) if logits_is_arr else None

            # Call 2: exam = afa.exam.Exam(data, logits)
            exam = afa_exam.Exam(data, logits)

            # Call 3: joint = exam.joint()
            joint = exam.joint()
            data_dig_2 = _data_digests(data)
            logits_dig_1 = _arr_digest(logits) if logits_is_arr else None
            joint_is_arr = isinstance(joint, np.ndarray)
            joint_dtype = str(getattr(joint, "dtype", None))
            joint_shape = list(getattr(joint, "shape", []))
            joint_dig_0 = _arr_digest(joint) if joint_is_arr else None

            # Call 4: policy = exam.policy(joint)
            policy = exam.policy(joint)
            data_dig_3 = _data_digests(data)
            logits_dig_2 = _arr_digest(logits) if logits_is_arr else None
            joint_dig_1 = _arr_digest(joint) if joint_is_arr else None
            params_ok_end = (_model_digest(reader) == shared_param_digest)
            policy_is_arr = isinstance(policy, np.ndarray)
            policy_dtype = str(getattr(policy, "dtype", None))
            policy_shape = list(getattr(policy, "shape", []))
            dt = time.perf_counter() - t0

            np.savez(
                work_dir / f"out_{tag}_{idx:02d}.npz",
                logits=np.asarray(logits),
                joint=np.asarray(joint),
                policy=np.asarray(policy),
            )
            return {
                "idx": idx,
                "elapsed_sec": dt,
                "hook_counts": counts_snap,
                "eval_mode": eval_after_pred,
                "params_unchanged": bool(params_ok_pred and params_ok_end),
                "data_unchanged": bool(data_dig_0 == data_dig_1 == data_dig_2 == data_dig_3),
                "logits_unchanged": bool(logits_is_arr and logits_dig_0 == logits_dig_1 == logits_dig_2),
                "joint_unchanged": bool(joint_is_arr and joint_dig_0 == joint_dig_1),
                "logits_meta": {"is_ndarray": logits_is_arr, "dtype": logits_dtype, "shape": logits_shape},
                "joint_meta": {"is_ndarray": joint_is_arr, "dtype": joint_dtype, "shape": joint_shape},
                "policy_meta": {"is_ndarray": policy_is_arr, "dtype": policy_dtype, "shape": policy_shape},
            }

        for idx in range(len(profiles)):
            meta["profiles"].append(run_one(idx, "main"))

        # 5. Two profile replays for determinism check
        for idx in replay_indices:
            meta["replays"].append(run_one(idx, "replay"))

        for h in shared_handles:
            h.remove()

        meta["ok"] = True
    except Exception as exc:
        meta["error"] = f"{type(exc).__name__}: {exc}"
        meta["traceback"] = traceback.format_exc()
    finally:
        meta["wall_sec"] = time.perf_counter() - t_start
        meta["peak_rss_mib"] = _peak_rss_mib()
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    return 0 if meta["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
