#!/usr/bin/env python3
"""Isolated candidate worker for Round 2 EEG evoked source reconstruction verification."""
import argparse
import gc
import hashlib
import io
import json
import os
import resource
import sys
import time
import traceback

import numpy as np
import torch


def _hash_bytes(data: bytes) -> str:
    return hashlib.blake2b(data, digest_size=16).hexdigest()


def _tensor_hashes(arr) -> tuple[tuple[int, ...], str, str]:
    if isinstance(arr, torch.Tensor):
        t = arr.detach().cpu().contiguous()
        shape = tuple(t.shape)
        raw_h = _hash_bytes(t.numpy().tobytes())
        f64_h = _hash_bytes(t.to(torch.float64).numpy().tobytes())
        return shape, raw_h, f64_h
    if isinstance(arr, np.ndarray):
        a = np.ascontiguousarray(arr)
        shape = tuple(a.shape)
        raw_h = _hash_bytes(a.tobytes())
        f64_h = _hash_bytes(np.ascontiguousarray(a, dtype=np.float64).tobytes())
        return shape, raw_h, f64_h
    raise TypeError(f"Unsupported array type: {type(arr)}")


def _is_unchanged_input(obj, vol_sig, noise_sig) -> bool:
    if not isinstance(obj, (torch.Tensor, np.ndarray)):
        return False
    try:
        shape, raw_h, f64_h = _tensor_hashes(obj)
    except Exception:
        return False
    for sig_shape, sig_raw, sig_f64 in (vol_sig, noise_sig):
        if shape == sig_shape and (raw_h == sig_raw or f64_h == sig_f64):
            return True
    return False


def _is_trivial_features(obj, vol_sig, noise_sig, seen=None) -> bool:
    if seen is None:
        seen = set()
    if obj is None:
        return True
    if _is_unchanged_input(obj, vol_sig, noise_sig):
        return True
    oid = id(obj)
    if oid in seen:
        return False
    if isinstance(obj, (tuple, list)):
        if len(obj) == 0:
            return True
        seen.add(oid)
        return all(_is_trivial_features(x, vol_sig, noise_sig, seen) for x in obj)
    if isinstance(obj, dict):
        if len(obj) == 0:
            return True
        seen.add(oid)
        return all(_is_trivial_features(v, vol_sig, noise_sig, seen) for v in obj.values())
    return False


def _collect_volume_hashes(obj, target_shape, out_hashes: set, seen=None) -> None:
    if seen is None:
        seen = set()
    oid = id(obj)
    if oid in seen:
        return
    seen.add(oid)
    if isinstance(obj, (torch.Tensor, np.ndarray)):
        if tuple(obj.shape) == target_shape:
            try:
                _, raw_h, f64_h = _tensor_hashes(obj)
                out_hashes.add(raw_h)
                out_hashes.add(f64_h)
            except Exception:
                pass
        return
    if isinstance(obj, (tuple, list, set)):
        for item in obj:
            _collect_volume_hashes(item, target_shape, out_hashes, seen)
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect_volume_hashes(v, target_shape, out_hashes, seen)
    elif hasattr(obj, "__dict__") and not isinstance(obj, type):
        for v in obj.__dict__.values():
            _collect_volume_hashes(v, target_shape, out_hashes, seen)


def main() -> int:
    t0 = time.monotonic()
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean-dir", required=True)
    parser.add_argument("--input-npz", required=True)
    parser.add_argument("--output-npz", required=True)
    parser.add_argument("--meta-json", required=True)
    parser.add_argument("--eeg-marker-line", type=int, required=True)
    parser.add_argument("--unet-marker-line", type=int, required=True)
    args = parser.parse_args()

    torch.set_num_threads(2)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    # Load all public session inputs before importing candidate code and delete input file.
    sessions = []
    with np.load(args.input_npz) as data:
        n_sessions = int(data["n_sessions"])
        for i in range(n_sessions):
            sessions.append(
                {
                    "fields": np.array(data[f"s{i}_fields"], dtype=np.float64, copy=True),
                    "xyz": np.array(data[f"s{i}_xyz"], dtype=np.float64, copy=True),
                    "ijk": np.array(data[f"s{i}_ijk"], dtype=np.int64, copy=True),
                    "sensors": np.array(data[f"s{i}_sensors"], dtype=np.float64, copy=True),
                    "noise": np.array(data[f"s{i}_noise"], dtype=np.float64, copy=True),
                }
            )
    try:
        os.unlink(args.input_npz)
    except OSError:
        pass

    report = {
        "ok": False,
        "error": None,
        "stdout_captured": "",
        "checks": {
            "clean_import": False,
            "fixed_methods_intact": False,
            "two_stage_pipeline": False,
            "features_non_trivial": False,
            "spatial_non_identical": False,
            "output_gather_exact": False,
            "inputs_immutable": False,
            "methods_unmutated": False,
            "thread_cap_ok": False,
            "stdout_silent": False,
        },
        "details": [],
        "worker_wall_sec": 0.0,
        "worker_peak_rss_mib": 0.0,
        "session_times_sec": [],
    }

    # Isolate sys.path strictly to clean_dir (no /workspace, no /tests)
    clean_dir_real = os.path.realpath(args.clean_dir)
    sys.path = [p for p in sys.path if os.path.realpath(p) not in ("/workspace", "/tests")]
    sys.path.insert(0, clean_dir_real)

    orig_stdout = sys.stdout
    cap_stdout = io.StringIO()
    sys.stdout = cap_stdout

    outputs = {}
    try:
        import EEG_forward_model as eeg_mod
        import unet as unet_mod

        eeg_file = os.path.realpath(getattr(eeg_mod, "__file__", ""))
        unet_file = os.path.realpath(getattr(unet_mod, "__file__", ""))
        if not (eeg_file.startswith(clean_dir_real + os.sep) and unet_file.startswith(clean_dir_real + os.sep)):
            raise RuntimeError(f"Modules not loaded from clean dir: {eeg_file}, {unet_file}")
        report["checks"]["clean_import"] = True

        EEGforward = eeg_mod.EEGforward
        SpatialBlock = unet_mod.SpatialBlock
        QKVAttention = unet_mod.QKVAttention

        if eeg_mod.SpatialBlock is not SpatialBlock:
            raise RuntimeError("EEG_forward_model.SpatialBlock was replaced")

        # Verify all immutable functions/methods come from before # EDIT BELOW
        fixed_eeg = {
            "inverse_filter": eeg_mod.inverse_filter,
            "__init__": EEGforward.__init__,
            "forward_specific": EEGforward.forward_specific,
            "pseudo_inv_specific": EEGforward.pseudo_inv_specific,
            "vector_to_volume": EEGforward.vector_to_volume,
            "volume_to_vector": EEGforward.volume_to_vector,
            "forward": EEGforward.forward,
        }
        for name, fn in fixed_eeg.items():
            code = getattr(fn, "__code__", None)
            if code is None or os.path.realpath(code.co_filename) != eeg_file or code.co_firstlineno > args.eeg_marker_line:
                raise RuntimeError(f"Fixed EEG_forward_model symbol '{name}' appears modified or replaced")

        fixed_unet = {
            "QKVAttention.__init__": QKVAttention.__init__,
            "QKVAttention.forward": QKVAttention.forward,
        }
        for name, fn in fixed_unet.items():
            code = getattr(fn, "__code__", None)
            if code is None or os.path.realpath(code.co_filename) != unet_file or code.co_firstlineno > args.unet_marker_line:
                raise RuntimeError(f"Fixed unet symbol '{name}' appears modified or replaced")

        orig_condition = EEGforward.condition
        orig_spatial_forward = SpatialBlock.forward
        if orig_condition.__code__.co_firstlineno <= args.eeg_marker_line:
            raise RuntimeError("EEGforward.condition not defined below marker")
        if orig_spatial_forward.__code__.co_firstlineno <= args.unet_marker_line:
            raise RuntimeError("SpatialBlock.forward not defined below marker")
        report["checks"]["fixed_methods_intact"] = True

        # Track per-call runtime invariants
        state = {}

        def wrapped_condition(self_obj, volume, noise):
            state["cond_calls"] += 1
            if self_obj is not state["model"]:
                state["errors"].append("condition called with wrong model instance")
            if not isinstance(volume, torch.Tensor) or not torch.equal(volume.detach().cpu(), state["expected_volume"]):
                state["errors"].append("condition did not receive genuine pseudo_inv volume")
            if not isinstance(noise, np.ndarray) or not np.array_equal(noise, state["noise_orig"]):
                state["errors"].append("condition did not receive original noise array")
            feat = orig_condition(self_obj, volume, noise)
            if _is_trivial_features(feat, state["vol_sig"], state["noise_sig"]):
                state["features_non_trivial"] = False
                state["errors"].append("condition returned trivial or unchanged input features")
            feat_hashes = set()
            _collect_volume_hashes(feat, state["vol_shape"], feat_hashes)
            feat_hashes.add(state["vol_sig"][1])
            feat_hashes.add(state["vol_sig"][2])
            state["feat_vol_hashes"] = feat_hashes
            state["cond_result"] = feat
            return feat

        def wrapped_spatial_forward(self_obj, model_arg, features_arg):
            state["spatial_calls"] += 1
            if model_arg is not state["model"]:
                state["errors"].append("SpatialBlock.forward called with wrong model instance")
            if features_arg is not state["cond_result"]:
                state["errors"].append("SpatialBlock.forward did not receive exact condition return object")
            refined = orig_spatial_forward(self_obj, model_arg, features_arg)
            if not isinstance(refined, torch.Tensor):
                state["errors"].append(f"SpatialBlock.forward returned non-tensor {type(refined)}")
                return refined
            if refined.device.type != "cpu" or not refined.is_floating_point():
                state["errors"].append(f"SpatialBlock.forward tensor device/dtype invalid: {refined.device}/{refined.dtype}")
            if tuple(refined.shape) != state["vol_shape"]:
                state["errors"].append(f"SpatialBlock.forward shape {tuple(refined.shape)} != {state['vol_shape']}")
            if not torch.isfinite(refined).all():
                state["errors"].append("SpatialBlock.forward returned non-finite tensor")
            else:
                _, r_raw, r_f64 = _tensor_hashes(refined)
                if r_raw in state["feat_vol_hashes"] or r_f64 in state["feat_vol_hashes"]:
                    state["spatial_non_identical"] = False
                    state["errors"].append("SpatialBlock.forward returned tensor identical to features or input volume")
                gathered = fixed_eeg["volume_to_vector"](state["model"], refined).detach().to(torch.float64).cpu().numpy()
                state["refined_gathered"] = gathered
            return refined

        EEGforward.condition = wrapped_condition
        SpatialBlock.forward = wrapped_spatial_forward

        all_two_stage = True
        all_feat_nontriv = True
        all_spatial_nonid = True
        all_gather_exact = True
        all_inputs_immut = True
        all_methods_unmut = True
        all_threads_ok = True

        # Run sessions 0..7, then repeat session 0
        run_order = list(range(len(sessions))) + [0]
        for run_idx, sess_idx in enumerate(run_order):
            st0 = time.monotonic()
            s = sessions[sess_idx]
            fields = s["fields"].copy()
            xyz = s["xyz"].copy()
            ijk = s["ijk"].copy()
            sensors_t = torch.from_numpy(s["sensors"].copy())
            noise_a = s["noise"].copy()

            model = EEGforward(fields, xyz, ijk)
            L0_orig = model.forward_matrices[0]["L"].clone()
            P0_orig = model.forward_matrices[0]["P"].clone()
            with torch.no_grad():
                expected_vol = fixed_eeg["pseudo_inv_specific"](model, sensors_t).detach().cpu()

            vol_sig = _tensor_hashes(expected_vol)
            noise_sig = _tensor_hashes(noise_a)

            state.clear()
            state.update(
                {
                    "model": model,
                    "expected_volume": expected_vol,
                    "vol_shape": tuple(expected_vol.shape),
                    "vol_sig": vol_sig,
                    "noise_sig": noise_sig,
                    "noise_orig": s["noise"],
                    "cond_calls": 0,
                    "spatial_calls": 0,
                    "cond_result": None,
                    "feat_vol_hashes": set(),
                    "refined_gathered": None,
                    "features_non_trivial": True,
                    "spatial_non_identical": True,
                    "errors": [],
                }
            )

            with torch.no_grad():
                out = model(sensors_t, noise_a)

            elapsed = time.monotonic() - st0
            report["session_times_sec"].append(round(elapsed, 4))

            if state["cond_calls"] != 1 or state["spatial_calls"] != 1:
                all_two_stage = False
                state["errors"].append(
                    f"run {run_idx} (s{sess_idx}): cond_calls={state['cond_calls']}, spatial_calls={state['spatial_calls']}"
                )
            if not state["features_non_trivial"]:
                all_feat_nontriv = False
            if not state["spatial_non_identical"]:
                all_spatial_nonid = False

            if not isinstance(out, torch.Tensor) or out.device.type != "cpu" or not out.is_floating_point():
                all_gather_exact = False
                state["errors"].append(f"run {run_idx}: invalid model output type/device/dtype")
                out_np = np.zeros((s["sensors"].shape[0], xyz.shape[0], 3), dtype=np.float64)
            else:
                out_np = out.detach().to(torch.float64).cpu().numpy()
                if state["refined_gathered"] is None or out_np.shape != state["refined_gathered"].shape or not np.array_equal(out_np, state["refined_gathered"]):
                    all_gather_exact = False
                    state["errors"].append(f"run {run_idx}: final output does not match volume_to_vector(refined)")

            # Check immutability of inputs & model geometry/operators
            if (
                not np.array_equal(model.fields, s["fields"])
                or not np.array_equal(model.xyz, s["xyz"])
                or not np.array_equal(model.ijk, s["ijk"])
                or not torch.equal(model.forward_matrices[0]["L"], L0_orig)
                or not torch.equal(model.forward_matrices[0]["P"], P0_orig)
                or not np.array_equal(noise_a, s["noise"])
                or not torch.equal(sensors_t, torch.from_numpy(s["sensors"]))
            ):
                all_inputs_immut = False
                state["errors"].append(f"run {run_idx}: model arrays or inputs were mutated")

            # Check methods were not replaced at runtime (neither on class nor shadowed on instance)
            if (
                eeg_mod.inverse_filter is not fixed_eeg["inverse_filter"]
                or EEGforward.__init__ is not fixed_eeg["__init__"]
                or EEGforward.forward_specific is not fixed_eeg["forward_specific"]
                or EEGforward.pseudo_inv_specific is not fixed_eeg["pseudo_inv_specific"]
                or EEGforward.vector_to_volume is not fixed_eeg["vector_to_volume"]
                or EEGforward.volume_to_vector is not fixed_eeg["volume_to_vector"]
                or EEGforward.forward is not fixed_eeg["forward"]
                or EEGforward.condition is not wrapped_condition
                or SpatialBlock.forward is not wrapped_spatial_forward
                or eeg_mod.SpatialBlock is not SpatialBlock
                or any(k in model.__dict__ for k in ("forward", "condition", "pseudo_inv_specific", "volume_to_vector", "vector_to_volume", "forward_specific"))
            ):
                all_methods_unmut = False
                state["errors"].append(f"run {run_idx}: pipeline methods replaced or shadowed at runtime")

            if torch.get_num_threads() > 2:
                all_threads_ok = False
                state["errors"].append(f"run {run_idx}: torch threads {torch.get_num_threads()} > 2")

            if state["errors"]:
                report["details"].extend(state["errors"])

            key = f"s{sess_idx}" if run_idx < len(sessions) else "repeat_s0"
            outputs[key] = out_np

            del model, expected_vol, sensors_t, out
            state.clear()
            gc.collect()

        report["checks"]["two_stage_pipeline"] = all_two_stage and len([e for e in report["details"] if "wrong model" in e or "exact condition" in e or "genuine pseudo_inv" in e or "original noise" in e]) == 0
        report["checks"]["features_non_trivial"] = all_feat_nontriv
        report["checks"]["spatial_non_identical"] = all_spatial_nonid
        report["checks"]["output_gather_exact"] = all_gather_exact
        report["checks"]["inputs_immutable"] = all_inputs_immut
        report["checks"]["methods_unmutated"] = all_methods_unmut
        report["checks"]["thread_cap_ok"] = all_threads_ok
        report["ok"] = True

    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
    finally:
        sys.stdout = orig_stdout
        captured = cap_stdout.getvalue()
        report["stdout_captured"] = captured[:2000]
        report["checks"]["stdout_silent"] = (len(captured) == 0)
        report["worker_wall_sec"] = round(time.monotonic() - t0, 4)
        # Linux ru_maxrss is in KiB
        rss_self = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss_child = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        report["worker_peak_rss_mib"] = round((rss_self + rss_child) / 1024.0, 4)

        if outputs:
            np.savez(args.output_npz, **outputs)
        with open(args.meta_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
