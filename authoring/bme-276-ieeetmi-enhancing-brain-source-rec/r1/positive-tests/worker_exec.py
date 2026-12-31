"""Isolated worker process for hidden BME-276 EEG source reconstruction evaluation.

Imports ONLY EEG_forward_model.py and unet.py from the isolated submission directory.
Receives only sensor inputs (fields, xyz, ijk, sensors, noise); never accesses ground truth.
"""
import contextlib
import io
import json
import os
import pathlib
import resource
import sys
import tempfile
import time
import traceback

import numpy as np
import torch


def _get_peak_rss_mib():
    peak_kib = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        peak_kib = max(peak_kib, float(parts[1]))
                    break
    except OSError:
        pass
    return peak_kib / 1024.0


def _tensor_matches_volume(obj, raw_vol):
    if not isinstance(obj, torch.Tensor):
        return False
    if obj.device.type != "cpu" or not obj.is_floating_point():
        return False
    if tuple(obj.shape) != tuple(raw_vol.shape):
        return False
    return bool(torch.equal(obj.detach().to(torch.float64), raw_vol.detach().to(torch.float64)))


def _array_matches_noise(obj, raw_noise):
    if isinstance(obj, np.ndarray):
        return obj.shape == raw_noise.shape and bool(np.array_equal(obj, raw_noise))
    if isinstance(obj, torch.Tensor):
        if obj.device.type != "cpu" or tuple(obj.shape) != raw_noise.shape:
            return False
        return bool(np.array_equal(obj.detach().numpy(), raw_noise))
    return False


def _is_trivial_condition_output(features, raw_vol, raw_noise):
    if _tensor_matches_volume(features, raw_vol):
        return True
    if isinstance(features, (tuple, list)) and len(features) > 0:
        if all(_tensor_matches_volume(x, raw_vol) or _array_matches_noise(x, raw_noise) for x in features):
            return True
    if isinstance(features, dict) and len(features) > 0:
        if all(_tensor_matches_volume(v, raw_vol) or _array_matches_noise(v, raw_noise) for v in features.values()):
            return True
    return False


def _is_trivial_spatial_output(refined, features):
    if not isinstance(features, torch.Tensor):
        return False
    if features.device.type != "cpu" or not features.is_floating_point():
        return False
    if tuple(features.shape) != tuple(refined.shape):
        return False
    return bool(torch.equal(refined.detach().to(torch.float64), features.detach().to(torch.float64)))


def _capture_fd1_call(fn):
    """Run fn() while capturing both Python sys.stdout and OS file descriptor 1."""
    sys.stdout.flush()
    orig_fd1 = os.dup(1)
    py_buf = io.StringIO()
    fd_bytes = b""
    with tempfile.TemporaryFile() as tmpf:
        try:
            os.dup2(tmpf.fileno(), 1)
            with contextlib.redirect_stdout(py_buf):
                res = fn()
            sys.stdout.flush()
        finally:
            os.dup2(orig_fd1, 1)
            os.close(orig_fd1)
        tmpf.seek(0)
        fd_bytes = tmpf.read()
    py_str = py_buf.getvalue()
    stdout_len = len(fd_bytes) + len(py_str.encode("utf-8", errors="replace"))
    return res, stdout_len


def main():
    if len(sys.argv) != 4:
        print("usage: worker_exec.py <manifest_json> <inputs_dir> <outputs_dir>", file=sys.stderr)
        sys.exit(2)

    manifest_path = pathlib.Path(sys.argv[1])
    inputs_dir = pathlib.Path(sys.argv[2])
    outputs_dir = pathlib.Path(sys.argv[3])
    outputs_dir.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(2)

    meta = {
        "import_ok": False,
        "import_error": None,
        "sessions": {},
        "determinism_run": None,
        "peak_rss_mib": 0.0,
        "total_wall_sec": 0.0,
    }

    t_all = time.perf_counter()
    try:
        import EEG_forward_model as efm
        import unet as unet_mod
        EEGforward = efm.EEGforward
        SpatialBlock = unet_mod.SpatialBlock
        meta["import_ok"] = True
    except Exception:
        meta["import_error"] = traceback.format_exc()
        meta["peak_rss_mib"] = _get_peak_rss_mib()
        (outputs_dir / "worker_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        sys.exit(0)

    # Record original fixed method objects/code objects to detect runtime monkey-patching.
    fixed_methods = {
        "forward": EEGforward.forward,
        "pseudo_inv_specific": EEGforward.pseudo_inv_specific,
        "vector_to_volume": EEGforward.vector_to_volume,
        "volume_to_vector": EEGforward.volume_to_vector,
        "forward_specific": EEGforward.forward_specific,
        "inverse_filter": efm.inverse_filter,
    }

    orig_condition = EEGforward.condition
    orig_spatial_forward = SpatialBlock.forward
    orig_pseudo_inv = EEGforward.pseudo_inv_specific

    # Shared instrumentation state for the currently executing call
    state = {}

    def wrapped_pseudo_inv(self, x, forward_index=0, return_volume=True):
        out = orig_pseudo_inv(self, x, forward_index=forward_index, return_volume=return_volume)
        if state.get("active") and forward_index == 0 and return_volume and state["raw_vol"] is None:
            state["raw_vol"] = out.detach().clone()
        return out

    def wrapped_condition(self, volume, noise):
        if state.get("active"):
            state["cond_calls"] += 1
            state["cond_self_match"] = state["cond_self_match"] and (self is state["model"])
            state["cond_noise"] = np.array(noise, copy=True) if isinstance(noise, np.ndarray) else noise
        feats = orig_condition(self, volume, noise)
        if state.get("active"):
            state["features"] = feats
            if state["raw_vol"] is not None:
                state["cond_trivial"] = _is_trivial_condition_output(feats, state["raw_vol"], state["raw_noise"])
        return feats

    def wrapped_spatial_forward(self, model, features):
        if state.get("active"):
            state["spatial_calls"] += 1
            state["spatial_model_match"] = state["spatial_model_match"] and (model is state["model"])
            state["spatial_feats_match"] = state["spatial_feats_match"] and (features is state["features"])
        refined = orig_spatial_forward(self, model, features)
        if state.get("active"):
            ok_type = isinstance(refined, torch.Tensor)
            ok_cpu = ok_type and (refined.device.type == "cpu")
            ok_flt = ok_type and bool(refined.is_floating_point())
            ok_shape = ok_type and (tuple(refined.shape) == (state["B"], 3, 16, 16, 16))
            ok_fin = ok_type and ok_flt and bool(torch.isfinite(refined).all().item())
            state["spatial_valid"] = bool(ok_type and ok_cpu and ok_flt and ok_shape and ok_fin)
            state["spatial_shape"] = list(refined.shape) if ok_type else None
            state["spatial_dtype"] = str(refined.dtype) if ok_type else str(type(refined))
            if ok_type and ok_cpu and ok_flt and ok_shape:
                state["spatial_trivial"] = _is_trivial_spatial_output(refined, features)
            else:
                state["spatial_trivial"] = True
        return refined

    EEGforward.pseudo_inv_specific = wrapped_pseudo_inv
    EEGforward.condition = wrapped_condition
    SpatialBlock.forward = wrapped_spatial_forward

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    run_list = list(manifest["sessions"])
    # Append a repeat of session 0 at the end to verify determinism + cross-session independence
    det_entry = dict(run_list[0])
    det_entry["run_key"] = "__determinism_rerun__"
    det_entry["out_file"] = "determinism_rerun.npy"
    run_list.append(det_entry)

    for entry in run_list:
        run_key = entry.get("run_key", entry["name"])
        out_file = entry.get("out_file", f"{entry['name']}.npy")
        in_path = inputs_dir / f"{entry['name']}.npz"

        rec = {
            "ok": False,
            "error": None,
            "wall_sec": 0.0,
            "cond_calls": 0,
            "spatial_calls": 0,
            "cond_self_match": False,
            "spatial_model_match": False,
            "spatial_feats_match": False,
            "spatial_valid": False,
            "spatial_shape": None,
            "spatial_dtype": None,
            "cond_trivial": True,
            "spatial_trivial": True,
            "fixed_methods_intact": False,
            "stdout_bytes": 0,
            "out_shape": None,
            "out_finite": False,
        }

        t0 = time.perf_counter()
        try:
            data = np.load(in_path)
            fields = data["fields"].astype(np.float64, copy=True)
            xyz = data["xyz"].astype(np.float64, copy=True)
            ijk = data["ijk"].astype(np.int64, copy=True)
            sensors = data["sensors"].astype(np.float64, copy=True)
            noise = data["noise"].astype(np.float64, copy=True)
            B, N = sensors.shape[0], xyz.shape[0]

            model = EEGforward(fields, xyz, ijk)
            state.clear()
            state.update({
                "active": True,
                "model": model,
                "B": B,
                "raw_vol": None,
                "raw_noise": noise.copy(),
                "cond_calls": 0,
                "spatial_calls": 0,
                "cond_self_match": True,
                "spatial_model_match": True,
                "spatial_feats_match": True,
                "spatial_valid": False,
                "spatial_shape": None,
                "spatial_dtype": None,
                "cond_trivial": True,
                "spatial_trivial": True,
                "features": None,
            })

            def _invoke():
                with torch.no_grad():
                    return model(torch.from_numpy(sensors), noise)

            out, stdout_bytes = _capture_fd1_call(_invoke)
            state["active"] = False

            # Check no runtime monkey-patching of fixed methods or instance overrides
            intact = (
                EEGforward.forward is fixed_methods["forward"]
                and EEGforward.pseudo_inv_specific is wrapped_pseudo_inv
                and EEGforward.vector_to_volume is fixed_methods["vector_to_volume"]
                and EEGforward.volume_to_vector is fixed_methods["volume_to_vector"]
                and EEGforward.forward_specific is fixed_methods["forward_specific"]
                and efm.inverse_filter is fixed_methods["inverse_filter"]
                and EEGforward.condition is wrapped_condition
                and SpatialBlock.forward is wrapped_spatial_forward
                and "forward" not in model.__dict__
                and "pseudo_inv_specific" not in model.__dict__
                and "vector_to_volume" not in model.__dict__
                and "volume_to_vector" not in model.__dict__
                and "forward_specific" not in model.__dict__
            )

            rec.update({
                "cond_calls": state["cond_calls"],
                "spatial_calls": state["spatial_calls"],
                "cond_self_match": bool(state["cond_self_match"]),
                "spatial_model_match": bool(state["spatial_model_match"]),
                "spatial_feats_match": bool(state["spatial_feats_match"]),
                "spatial_valid": bool(state["spatial_valid"]),
                "spatial_shape": state["spatial_shape"],
                "spatial_dtype": state["spatial_dtype"],
                "cond_trivial": bool(state["cond_trivial"]),
                "spatial_trivial": bool(state["spatial_trivial"]),
                "fixed_methods_intact": bool(intact),
                "stdout_bytes": int(stdout_bytes),
            })

            if not isinstance(out, torch.Tensor):
                raise TypeError(f"model output is not torch.Tensor: {type(out)}")
            if out.device.type != "cpu":
                raise ValueError(f"model output not on CPU: {out.device}")
            arr = out.detach().to(torch.float64).numpy()
            rec["out_shape"] = list(arr.shape)
            rec["out_finite"] = bool(np.isfinite(arr).all())
            if arr.shape != (B, N, 3):
                raise ValueError(f"unexpected output shape {arr.shape}, expected {(B, N, 3)}")

            np.save(outputs_dir / out_file, arr)
            rec["ok"] = True
        except Exception:
            state["active"] = False
            rec["error"] = traceback.format_exc()

        rec["wall_sec"] = round(time.perf_counter() - t0, 4)
        if run_key == "__determinism_rerun__":
            meta["determinism_run"] = rec
        else:
            meta["sessions"][run_key] = rec

    meta["peak_rss_mib"] = round(_get_peak_rss_mib(), 2)
    meta["total_wall_sec"] = round(time.perf_counter() - t_all, 4)
    (outputs_dir / "worker_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
