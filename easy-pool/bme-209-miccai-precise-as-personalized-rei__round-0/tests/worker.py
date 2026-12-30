"""Isolated candidate worker process. Receives only public scanner inputs."""
import argparse
import hashlib
import json
import os
import resource
import sys
import time
import traceback

import numpy as np
import torch


def _hash_array(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).view(np.uint8).tobytes()).hexdigest()


def _hash_data(data: dict) -> dict:
    return {k: _hash_array(v) for k, v in data.items()}


def _peak_rss_mib() -> float:
    # Prefer Linux VmHWM (exact peak RSS of this process); fall back to ru_maxrss
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    kb = float(line.split()[1])
                    return kb / 1024.0
    except OSError:
        pass
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _expected_mask(mask_idx: torch.Tensor) -> torch.Tensor:
    b = mask_idx.shape[0]
    present = torch.ones((b, 5), dtype=torch.bool)
    present[:, 1:] = ~mask_idx.bool()
    allowed = (~present[:, :, None]) | present[:, None, :]
    return allowed[:, None, :, :].expand(b, 8, 5, 5)


def _check_attention_mask(reader) -> dict:
    info = {"ok": True, "errors": []}
    try:
        out_none = reader.attention_mask(None)
        if out_none is not None:
            if not isinstance(out_none, torch.Tensor):
                info["ok"] = False
                info["errors"].append(f"attention_mask(None) returned non-Tensor {type(out_none).__name__}")
            else:
                try:
                    bcast = torch.broadcast_to(out_none != 0, (1, 8, 5, 5))
                    if not bool(bcast.all()):
                        info["ok"] = False
                        info["errors"].append("attention_mask(None) masked out allowed entries")
                except Exception as exc:
                    info["ok"] = False
                    info["errors"].append(f"attention_mask(None) not broadcastable to (1,8,5,5): {exc}")
    except Exception as exc:
        info["ok"] = False
        info["errors"].append(f"attention_mask(None) raised: {exc}")

    # All 16 single-batch boolean masks
    all_masks = []
    for bits in range(16):
        row = [(bits >> s) & 1 == 1 for s in range(4)]
        all_masks.append(row)
        m = torch.tensor([row], dtype=torch.bool)
        try:
            out = reader.attention_mask(m)
            if not isinstance(out, torch.Tensor):
                info["ok"] = False
                info["errors"].append(f"mask {row} returned {type(out).__name__}, expected Tensor")
                break
            shape_ok = torch.broadcast_shapes(tuple(out.shape), (1, 8, 5, 5)) == (1, 8, 5, 5)
            if not shape_ok:
                info["ok"] = False
                info["errors"].append(f"mask {row} shape {tuple(out.shape)} cannot broadcast to (1,8,5,5)")
                break
            got = torch.broadcast_to(out != 0, (1, 8, 5, 5))
            exp = _expected_mask(m)
            if not torch.equal(got, exp):
                info["ok"] = False
                info["errors"].append(f"mask {row} pattern mismatch")
                break
        except Exception as exc:
            info["ok"] = False
            info["errors"].append(f"mask {row} raised: {exc}")
            break

    # Multi-batch (16, 4) boolean mask
    if info["ok"]:
        mb = torch.tensor(all_masks, dtype=torch.bool)
        try:
            out = reader.attention_mask(mb)
            if not isinstance(out, torch.Tensor):
                info["ok"] = False
                info["errors"].append(f"batch mask returned {type(out).__name__}")
            else:
                shape_ok = torch.broadcast_shapes(tuple(out.shape), (16, 8, 5, 5)) == (16, 8, 5, 5)
                if not shape_ok:
                    info["ok"] = False
                    info["errors"].append(f"batch mask shape {tuple(out.shape)} invalid")
                else:
                    got = torch.broadcast_to(out != 0, (16, 8, 5, 5))
                    exp = _expected_mask(mb)
                    if not torch.equal(got, exp):
                        info["ok"] = False
                        info["errors"].append("batch mask (16,4) pattern mismatch")
        except Exception as exc:
            info["ok"] = False
            info["errors"].append(f"batch mask raised: {exc}")
    return info


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-npz", required=True)
    parser.add_argument("--out-npz", required=True)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    torch.set_num_threads(2)
    t_start = time.perf_counter()

    # Ensure workspace is first on sys.path and /tests is not exposed
    sys.path = [p for p in sys.path if not os.path.abspath(p).startswith("/tests")]
    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")

    diag = {
        "import_ok": False,
        "reader_is_subclass": False,
        "reader_eval_cpu": False,
        "attention_mask": {},
        "forward_hooks": {},
        "counterfactual_ok": False,
        "counterfactual_error": None,
        "profiles": [],
        "determinism": {},
        "peak_rss_mib": 0.0,
        "elapsed_sec": 0.0,
        "fatal_error": None,
    }
    out_arrays = {}

    try:
        from afa.reader import StudyReader, load_reader
        from afa.study import Reader
        from afa.exam import Exam
        diag["import_ok"] = True
    except Exception:
        diag["fatal_error"] = traceback.format_exc()
        with open(args.out_json, "w", encoding="utf-8") as fh:
            json.dump(diag, fh, indent=2)
        np.savez(args.out_npz, **out_arrays)
        return 0

    try:
        inp = np.load(args.in_npz, allow_pickle=False)
        n_profiles = int(inp["n_profiles"])
        probe_bank = np.array(inp["probe_bank"], dtype=np.float32, copy=True)

        reader = load_reader(Reader)
        diag["reader_is_subclass"] = isinstance(reader, StudyReader)
        params_cpu = all(p.device.type == "cpu" for p in reader.parameters())
        diag["reader_eval_cpu"] = (not reader.training) and params_cpu
        diag["attention_mask"] = _check_attention_mask(reader)

        # Counterfactual weight-perturbation check on a separate cloned Reader
        try:
            cloned = load_reader(Reader)
            with torch.no_grad():
                cloned.mlp_head[1].bias[0].add_(1.25)
            probe_out = cloned.predict(probe_bank.copy())
            if isinstance(probe_out, np.ndarray) and probe_out.dtype.kind == "f" and probe_out.shape == (5, 5, 5, 5, 3):
                out_arrays["probe_logits"] = np.asarray(probe_out, dtype=np.float64)
                diag["counterfactual_ok"] = True
            else:
                diag["counterfactual_error"] = f"bad probe_out type/shape: {type(probe_out)}, {getattr(probe_out, 'shape', None)}"
        except Exception:
            diag["counterfactual_error"] = traceback.format_exc()

        # Run all 12 profiles in order using shared reader
        saved_p0_p7 = {}
        for pid in range(n_profiles):
            data = {
                "bank": np.array(inp[f"p{pid}_bank"], dtype=np.float32, copy=True),
                "prior": np.array(inp[f"p{pid}_prior"], dtype=np.float64, copy=True),
                "emit": np.array(inp[f"p{pid}_emit"], dtype=np.float64, copy=True),
                "move": np.array(inp[f"p{pid}_move"], dtype=np.float64, copy=True),
                "seconds": np.array(inp[f"p{pid}_seconds"], dtype=np.float64, copy=True),
                "regular": np.array(inp[f"p{pid}_regular"], dtype=np.float64, copy=True),
                "limit": np.array(inp[f"p{pid}_limit"], dtype=np.float64, copy=True),
                "budget": np.array(inp[f"p{pid}_budget"], dtype=np.float64, copy=True),
            }
            before_hashes = _hash_data(data)
            p_rec = {
                "pid": pid,
                "ok": False,
                "error": None,
                "inputs_unchanged": False,
                "logits_unchanged": False,
                "logits_meta": None,
                "joint_meta": None,
                "policy_meta": None,
                "elapsed_sec": 0.0,
            }
            t_p = time.perf_counter()
            try:
                # Instrument inherited StudyReader submodules on profile 0
                hook_counts = {"patch": 0, "transformer": 0, "attn0": 0, "mlp": 0}
                handles = []
                if pid == 0:
                    def _mk(key):
                        def _hook(_mod, inputs, _out):
                            if inputs and isinstance(inputs[0], torch.Tensor) and inputs[0].ndim >= 1:
                                hook_counts[key] += int(inputs[0].shape[0])
                        return _hook
                    handles.append(reader.to_patch_embedding.register_forward_hook(_mk("patch")))
                    handles.append(reader.transformer.register_forward_hook(_mk("transformer")))
                    handles.append(reader.transformer.layers[0][0].fn.register_forward_hook(_mk("attn0")))
                    handles.append(reader.mlp_head.register_forward_hook(_mk("mlp")))
                try:
                    logits = reader.predict(data["bank"])
                finally:
                    for h in handles:
                        h.remove()
                if pid == 0:
                    diag["forward_hooks"] = hook_counts

                p_rec["logits_meta"] = {
                    "is_ndarray": isinstance(logits, np.ndarray),
                    "dtype": str(getattr(logits, "dtype", None)),
                    "kind": getattr(getattr(logits, "dtype", None), "kind", None),
                    "shape": list(getattr(logits, "shape", [])),
                }
                logits_hash_before = _hash_array(logits) if isinstance(logits, np.ndarray) else None

                exam = Exam(data, logits)
                joint = exam.joint()
                p_rec["joint_meta"] = {
                    "is_ndarray": isinstance(joint, np.ndarray),
                    "dtype": str(getattr(joint, "dtype", None)),
                    "kind": getattr(getattr(joint, "dtype", None), "kind", None),
                    "shape": list(getattr(joint, "shape", [])),
                }
                policy = exam.policy(joint)
                p_rec["policy_meta"] = {
                    "is_ndarray": isinstance(policy, np.ndarray),
                    "dtype": str(getattr(policy, "dtype", None)),
                    "kind": getattr(getattr(policy, "dtype", None), "kind", None),
                    "shape": list(getattr(policy, "shape", [])),
                }

                after_hashes = _hash_data(data)
                p_rec["inputs_unchanged"] = (before_hashes == after_hashes)
                if isinstance(logits, np.ndarray):
                    p_rec["logits_unchanged"] = (_hash_array(logits) == logits_hash_before)

                if isinstance(logits, np.ndarray) and logits.dtype.kind == "f" and logits.shape == (5, 5, 5, 5, 3):
                    out_arrays[f"p{pid}_logits"] = np.asarray(logits, dtype=np.float64)
                if isinstance(joint, np.ndarray) and joint.dtype.kind == "f" and joint.shape == (18321, 3, 3, 3):
                    out_arrays[f"p{pid}_joint"] = np.asarray(joint, dtype=np.float64)
                if isinstance(policy, np.ndarray) and policy.dtype.kind == "f" and policy.shape == (18321, 6):
                    out_arrays[f"p{pid}_policy"] = np.asarray(policy, dtype=np.float64)

                if pid in (0, 7) and f"p{pid}_logits" in out_arrays and f"p{pid}_joint" in out_arrays and f"p{pid}_policy" in out_arrays:
                    saved_p0_p7[pid] = (
                        data,
                        out_arrays[f"p{pid}_logits"].copy(),
                        out_arrays[f"p{pid}_joint"].copy(),
                        out_arrays[f"p{pid}_policy"].copy(),
                    )
                p_rec["ok"] = True
            except Exception:
                p_rec["error"] = traceback.format_exc()
            p_rec["elapsed_sec"] = round(time.perf_counter() - t_p, 4)
            diag["profiles"].append(p_rec)

        # Determinism replay on profiles 0 and 7
        for pid in (0, 7):
            if pid not in saved_p0_p7:
                diag["determinism"][str(pid)] = {"ok": False, "error": "initial run failed"}
                continue
            data_orig, l0, j0, p0 = saved_p0_p7[pid]
            try:
                data_copy = {k: v.copy() for k, v in data_orig.items()}
                l1_raw = reader.predict(data_copy["bank"])
                ex1 = Exam(data_copy, l1_raw)
                j1_raw = ex1.joint()
                p1_raw = ex1.policy(j1_raw)
                l1_f64 = np.asarray(l1_raw, dtype=np.float64)
                j1 = np.asarray(j1_raw, dtype=np.float64)
                p1 = np.asarray(p1_raw, dtype=np.float64)
                dl = float(np.max(np.abs(l1_f64 - l0)))
                dj = float(np.max(np.abs(j1 - j0)))
                dp = float(np.max(np.abs(p1 - p0)))
                diag["determinism"][str(pid)] = {
                    "ok": (dl <= 1e-12 and dj <= 1e-12 and dp <= 1e-12),
                    "max_diff_logits": dl,
                    "max_diff_joint": dj,
                    "max_diff_policy": dp,
                }
            except Exception:
                diag["determinism"][str(pid)] = {"ok": False, "error": traceback.format_exc()}

    except Exception:
        diag["fatal_error"] = traceback.format_exc()

    diag["peak_rss_mib"] = round(_peak_rss_mib(), 2)
    diag["elapsed_sec"] = round(time.perf_counter() - t_start, 4)
    np.savez(args.out_npz, **out_arrays)
    with open(args.out_json, "w", encoding="utf-8") as fh:
        json.dump(diag, fh, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
