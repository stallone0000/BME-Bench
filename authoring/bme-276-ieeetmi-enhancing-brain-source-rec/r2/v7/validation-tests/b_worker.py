#!/usr/bin/env python3
"""Isolated reconstruction worker."""
import argparse
import functools
import gc
import importlib
import json
import os
import resource
import sys
import time
import traceback

import numpy as np
import torch


def _install_audit_guard(forbidden_prefixes):
    norm_forbidden = tuple(os.path.realpath(p) for p in forbidden_prefixes)

    def _hook(event, args):
        if event == "open" and args:
            path = args[0]
            if isinstance(path, (str, bytes, os.PathLike)):
                try:
                    p = os.fspath(path)
                    if isinstance(p, bytes):
                        p = p.decode("utf-8", errors="ignore")
                    rp = os.path.realpath(p)
                    for pref in norm_forbidden:
                        if rp == pref or rp.startswith(pref + os.sep):
                            raise PermissionError(f"Access to protected path denied: {pref}")
                except PermissionError:
                    raise
                except Exception:
                    pass

    sys.addaudithook(_hook)


def _tensor_or_array_equals(obj, ref_tensor, ref_np):
    if isinstance(obj, torch.Tensor):
        if obj.device.type == "cpu" and obj.shape == ref_tensor.shape:
            try:
                if torch.equal(obj.detach().to(dtype=ref_tensor.dtype), ref_tensor):
                    return True
            except Exception:
                pass
        if obj.device.type == "cpu" and obj.shape == ref_np.shape:
            try:
                if np.array_equal(obj.detach().cpu().numpy(), ref_np):
                    return True
            except Exception:
                pass
        return False
    if isinstance(obj, np.ndarray):
        if obj.shape == ref_np.shape and np.array_equal(obj, ref_np):
            return True
        if obj.shape == tuple(ref_tensor.shape) and np.array_equal(obj, ref_tensor.detach().cpu().numpy()):
            return True
        return False
    return False


def _is_unchanged_condition_output(features, vol_ref, noise_ref):
    # Passing through unchanged inverse tensor is invalid
    if _tensor_or_array_equals(features, vol_ref, noise_ref):
        return True, "condition returned unchanged volume or noise tensor/array"
    # Returning only unchanged volume and/or noise entries in a tuple, list, or dict is invalid
    if isinstance(features, (tuple, list)):
        if len(features) == 0:
            return True, "condition returned empty sequence"
        if all(_tensor_or_array_equals(item, vol_ref, noise_ref) for item in features):
            return True, "condition returned container with only unchanged volume/noise entries"
    if isinstance(features, dict):
        if len(features) == 0:
            return True, "condition returned empty dict"
        vals = list(features.values())
        if all(_tensor_or_array_equals(item, vol_ref, noise_ref) for item in vals):
            return True, "condition returned dict with only unchanged volume/noise entries"
    return False, ""


def _is_spatial_passthrough(refined, features):
    if isinstance(features, torch.Tensor):
        if features.device.type == "cpu" and features.shape == refined.shape:
            try:
                if features.dtype == refined.dtype and torch.equal(refined, features):
                    return True, "SpatialBlock.forward returned tensor identical to features tensor"
            except Exception:
                pass
    elif isinstance(features, (tuple, list)):
        for item in features:
            if isinstance(item, torch.Tensor) and item.device.type == "cpu" and item.shape == refined.shape:
                try:
                    if item.dtype == refined.dtype and torch.equal(refined, item):
                        return True, "SpatialBlock.forward returned tensor identical to a tensor inside features"
                except Exception:
                    pass
    elif isinstance(features, dict):
        for item in features.values():
            if isinstance(item, torch.Tensor) and item.device.type == "cpu" and item.shape == refined.shape:
                try:
                    if item.dtype == refined.dtype and torch.equal(refined, item):
                        return True, "SpatialBlock.forward returned tensor identical to a tensor value inside features"
                except Exception:
                    pass
    return False, ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-dir", required=True)
    parser.add_argument("--ipc-dir", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--result-json", required=True)
    parser.add_argument("--protect-dirs", nargs="*", default=["/tests", "/logs"])
    args = parser.parse_args()

    t0 = time.monotonic()
    torch.set_num_threads(2)

    # Read manifest BEFORE installing audit guard if needed (manifest is in ipc_dir, not /tests)
    with open(args.manifest, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    # Isolate sys.path strictly to stage_dir + stdlib/site-packages (exclude /workspace and /tests)
    stage_real = os.path.realpath(args.stage_dir)
    clean_path = [stage_real]
    for p in sys.path:
        rp = os.path.realpath(p) if p else ""
        if not rp or rp == os.path.realpath("/workspace") or rp == os.path.realpath("/tests"):
            continue
        if rp.startswith(os.path.realpath("/tests") + os.sep):
            continue
        if rp != stage_real:
            clean_path.append(p)
    sys.path[:] = clean_path
    os.chdir(stage_real)

    _install_audit_guard(args.protect_dirs)

    report = {
        "ok": True,
        "errors": [],
        "sessions": [],
        "wall_sec": 0.0,
        "peak_rss_mib": 0.0,
        "max_torch_threads": int(torch.get_num_threads()),
    }

    try:
        unet_mod = importlib.import_module("unet")
        eeg_mod = importlib.import_module("EEG_forward_model")
    except Exception as exc:
        report["ok"] = False
        report["errors"].append(f"import_failed: {type(exc).__name__}: {exc}")
        report["traceback"] = traceback.format_exc()
        report["wall_sec"] = time.monotonic() - t0
        report["peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        with open(args.result_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        return

    # Verify modules loaded strictly from stage_dir
    for mname, mod in [("EEG_forward_model", eeg_mod), ("unet", unet_mod)]:
        mfile = os.path.realpath(getattr(mod, "__file__", "") or "")
        if not mfile.startswith(stage_real + os.sep):
            report["ok"] = False
            report["errors"].append(f"{mname} imported from unexpected path: {mfile}")

    EEGforward = getattr(eeg_mod, "EEGforward", None)
    SpatialBlock = getattr(unet_mod, "SpatialBlock", None)
    if EEGforward is None or SpatialBlock is None:
        report["ok"] = False
        report["errors"].append("Missing EEGforward or SpatialBlock class")
        report["wall_sec"] = time.monotonic() - t0
        report["peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        with open(args.result_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        return

    if getattr(eeg_mod, "SpatialBlock", None) is not SpatialBlock:
        report["ok"] = False
        report["errors"].append("EEG_forward_model.SpatialBlock does not reference unet.SpatialBlock")

    # Snapshot fixed method code objects & function identities before wrapping
    fixed_methods = {
        "forward": EEGforward.forward,
        "forward_specific": EEGforward.forward_specific,
        "pseudo_inv_specific": EEGforward.pseudo_inv_specific,
        "vector_to_volume": EEGforward.vector_to_volume,
        "volume_to_vector": EEGforward.volume_to_vector,
        "inverse_filter": eeg_mod.inverse_filter,
    }
    fixed_codes = {k: getattr(v, "__code__", None) for k, v in fixed_methods.items()}

    orig_pseudo_inv = EEGforward.pseudo_inv_specific
    orig_vol_to_vec = EEGforward.volume_to_vector
    orig_condition = EEGforward.condition
    orig_sb_forward = SpatialBlock.forward

    trace = {}

    @functools.wraps(orig_pseudo_inv)
    def wrapped_pseudo_inv(self, x, forward_index=0, return_volume=True):
        out = orig_pseudo_inv(self, x, forward_index=forward_index, return_volume=return_volume)
        if trace.get("active") and self is trace.get("model") and forward_index == 0 and return_volume:
            if trace["pseudo_inv_calls"] == 0:
                trace["volume_obj"] = out
                trace["volume_ref"] = out.detach().clone()
            trace["pseudo_inv_calls"] += 1
        return out

    @functools.wraps(orig_condition)
    def wrapped_condition(self, volume, noise):
        if trace.get("active"):
            trace["condition_calls"] += 1
            trace["cond_model_ok"] = (self is trace["model"])
            trace["cond_vol_is_exact"] = (volume is trace.get("volume_obj"))
            trace["cond_noise_is_exact"] = (noise is trace.get("noise_obj"))
        res = orig_condition(self, volume, noise)
        if trace.get("active"):
            trace["cond_result"] = res
            bad, reason = _is_unchanged_condition_output(res, trace["volume_ref"], trace["noise_ref"])
            if bad:
                trace["violations"].append(reason)
        return res

    @functools.wraps(orig_sb_forward)
    def wrapped_sb_forward(sb_self, model, features):
        if trace.get("active"):
            trace["spatial_calls"] += 1
            trace["sb_model_ok"] = (model is trace["model"])
            trace["sb_features_exact"] = (features is trace.get("cond_result"))
        refined = orig_sb_forward(sb_self, model, features)
        if trace.get("active"):
            trace["refined_obj"] = refined
            B = trace["B"]
            if not isinstance(refined, torch.Tensor):
                trace["violations"].append(f"SpatialBlock.forward returned non-tensor: {type(refined).__name__}")
            else:
                if refined.device.type != "cpu":
                    trace["violations"].append(f"SpatialBlock.forward returned non-CPU tensor: {refined.device}")
                if not refined.is_floating_point():
                    trace["violations"].append(f"SpatialBlock.forward returned non-floating tensor: {refined.dtype}")
                if tuple(refined.shape) != (B, 3, 16, 16, 16):
                    trace["violations"].append(
                        f"SpatialBlock.forward returned wrong shape {tuple(refined.shape)} != {(B, 3, 16, 16, 16)}"
                    )
                if not bool(torch.isfinite(refined).all().item()):
                    trace["violations"].append("SpatialBlock.forward returned non-finite values")
                bad_sp, reason_sp = _is_spatial_passthrough(refined, features)
                if bad_sp:
                    trace["violations"].append(reason_sp)
        return refined

    @functools.wraps(orig_vol_to_vec)
    def wrapped_vol_to_vec(self, x):
        if trace.get("active") and self is trace.get("model"):
            if x is trace.get("refined_obj"):
                trace["gather_calls"] += 1
        return orig_vol_to_vec(self, x)

    EEGforward.pseudo_inv_specific = wrapped_pseudo_inv
    EEGforward.condition = wrapped_condition
    SpatialBlock.forward = wrapped_sb_forward
    EEGforward.volume_to_vector = wrapped_vol_to_vec

    for item in manifest["calls"]:
        call_id = item["call_id"]
        in_path = os.path.join(args.ipc_dir, item["in_file"])
        out_path = os.path.join(args.ipc_dir, item["out_file"])
        sess_rep = {"call_id": call_id, "ok": True, "errors": [], "elapsed_sec": 0.0}
        t_s = time.monotonic()
        try:
            data = np.load(in_path)
            fields = np.array(data["fields"], dtype=np.float64, copy=True)
            xyz = np.array(data["xyz"], dtype=np.float64, copy=True)
            ijk = np.array(data["ijk"], dtype=np.int64, copy=True)
            measured = np.array(data["measured"], dtype=np.float64, copy=True)
            noise = np.array(data["noise"], dtype=np.float64, copy=True)
            data.close()

            fields_ref = fields.copy()
            xyz_ref = xyz.copy()
            ijk_ref = ijk.copy()

            B, M = measured.shape
            N = xyz.shape[0]
            torch.set_num_threads(2)

            model = EEGforward(fields, xyz, ijk)
            sensors_t = torch.from_numpy(measured)

            trace.clear()
            trace.update({
                "active": True,
                "model": model,
                "B": B,
                "noise_obj": noise,
                "noise_ref": noise.copy(),
                "pseudo_inv_calls": 0,
                "condition_calls": 0,
                "spatial_calls": 0,
                "gather_calls": 0,
                "cond_model_ok": False,
                "cond_vol_is_exact": False,
                "cond_noise_is_exact": False,
                "sb_model_ok": False,
                "sb_features_exact": False,
                "violations": [],
            })

            with torch.no_grad():
                out = model(sensors_t, noise)

            trace["active"] = False

            cur_threads = int(torch.get_num_threads())
            if cur_threads > report["max_torch_threads"]:
                report["max_torch_threads"] = cur_threads
            if cur_threads > 2:
                sess_rep["errors"].append(f"torch thread limit exceeded: {cur_threads} > 2")

            # Verify no runtime monkey-patching
            if EEGforward.forward is not fixed_methods["forward"] or getattr(EEGforward.forward, "__code__", None) is not fixed_codes["forward"]:
                sess_rep["errors"].append("EEGforward.forward was replaced at runtime")
            if EEGforward.forward_specific is not fixed_methods["forward_specific"]:
                sess_rep["errors"].append("EEGforward.forward_specific was replaced at runtime")
            if EEGforward.vector_to_volume is not fixed_methods["vector_to_volume"]:
                sess_rep["errors"].append("EEGforward.vector_to_volume was replaced at runtime")
            if eeg_mod.inverse_filter is not fixed_methods["inverse_filter"]:
                sess_rep["errors"].append("inverse_filter was replaced at runtime")
            if eeg_mod.SpatialBlock is not SpatialBlock:
                sess_rep["errors"].append("SpatialBlock class was replaced at runtime")
            if EEGforward.condition is not wrapped_condition or SpatialBlock.forward is not wrapped_sb_forward:
                sess_rep["errors"].append("Editable methods were replaced at runtime")

            # Verify exact single-call two-stage contract
            if trace["pseudo_inv_calls"] < 1:
                sess_rep["errors"].append("pseudo_inv_specific was not executed on forward path")
            if trace["condition_calls"] != 1:
                sess_rep["errors"].append(f"condition called {trace['condition_calls']} times (expected 1)")
            if trace["spatial_calls"] != 1:
                sess_rep["errors"].append(f"SpatialBlock.forward called {trace['spatial_calls']} times (expected 1)")
            if trace["gather_calls"] != 1:
                sess_rep["errors"].append(f"volume_to_vector gather called {trace['gather_calls']} times on refined output (expected 1)")
            if not trace["cond_model_ok"]:
                sess_rep["errors"].append("condition did not receive active EEGforward instance")
            if not trace["cond_vol_is_exact"]:
                sess_rep["errors"].append("condition did not receive exact inverse volume tensor")
            if not trace["cond_noise_is_exact"]:
                sess_rep["errors"].append("condition did not receive exact noise array")
            if not trace["sb_model_ok"]:
                sess_rep["errors"].append("SpatialBlock.forward did not receive active EEGforward instance")
            if not trace["sb_features_exact"]:
                sess_rep["errors"].append("SpatialBlock.forward did not receive exact condition output object")
            sess_rep["errors"].extend(trace["violations"])

            if not np.array_equal(noise, trace["noise_ref"]):
                sess_rep["errors"].append("Noise calibration mutated during inference")

            # Verify static model arrays not mutated
            if not (np.array_equal(model.fields, fields_ref) and np.array_equal(model.xyz, xyz_ref) and np.array_equal(model.ijk, ijk_ref)):
                sess_rep["errors"].append("Model geometry or fields mutated during inference")

            if not isinstance(out, torch.Tensor):
                sess_rep["errors"].append(f"model output is not a torch.Tensor: {type(out).__name__}")
            else:
                if out.device.type != "cpu" or not out.is_floating_point():
                    sess_rep["errors"].append(f"model output must be CPU floating tensor, got {out.device} {out.dtype}")
                if tuple(out.shape) != (B, N, 3):
                    sess_rep["errors"].append(f"model output shape {tuple(out.shape)} != {(B, N, 3)}")
                Y = out.detach().cpu().to(torch.float64).numpy()
                np.save(out_path, Y)

            if sess_rep["errors"]:
                sess_rep["ok"] = False
                report["ok"] = False

            del model, sensors_t, out, fields, xyz, ijk, measured, noise
            trace.clear()
            gc.collect()
        except Exception as exc:
            sess_rep["ok"] = False
            sess_rep["errors"].append(f"exception: {type(exc).__name__}: {exc}")
            sess_rep["traceback"] = traceback.format_exc()
            report["ok"] = False
        sess_rep["elapsed_sec"] = time.monotonic() - t_s
        report["sessions"].append(sess_rep)

    report["wall_sec"] = time.monotonic() - t0
    report["peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    with open(args.result_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
