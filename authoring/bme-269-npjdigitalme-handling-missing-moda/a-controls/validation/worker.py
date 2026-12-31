"""Isolated candidate worker subprocess for paired transfer audit.

Imports candidate /workspace/survival.py inside a dedicated process, enforces read-only
C-contiguous float64 input contracts, checks immutability and output invariants, and reports
Linux peak RSS (VmHWM).
"""
import hashlib
import json
import os
import sys
import traceback
import numpy as np
import torch


def _read_vmhwm_mib() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    kb = float(line.split()[1])
                    return kb / 1024.0
    except OSError:
        pass
    import resource
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _arr_digest(arr: np.ndarray) -> str:
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _load_readonly(path: str) -> tuple[np.ndarray, str]:
    arr = np.ascontiguousarray(np.load(path), dtype=np.float64)
    digest = _arr_digest(arr)
    arr.flags.writeable = False
    return arr, digest


def main() -> int:
    channel = sys.stdout
    sys.stdout = sys.stderr
    sys.path.insert(0, "/workspace")
    try:
        import survival
    except Exception as exc:
        channel.write(json.dumps({"ok": False, "error": f"import survival failed: {exc}", "tb": traceback.format_exc()}) + "\n")
        channel.flush()
        return 0

    has_joint = hasattr(survival, "restore_joint")
    has_single = hasattr(survival, "restore")
    has_coxloss = hasattr(survival, "CoxLoss")
    is_nn_module = bool(has_coxloss and isinstance(survival.CoxLoss, type) and issubclass(survival.CoxLoss, torch.nn.Module))

    channel.write(
        json.dumps(
            {
                "ok": True,
                "has_joint": has_joint,
                "has_single": has_single,
                "has_coxloss": has_coxloss,
                "is_nn_module": is_nn_module,
            }
        )
        + "\n"
    )
    channel.flush()

    for raw_line in sys.stdin:
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        req = json.loads(raw_line)
        cmd = req["cmd"]

        try:
            if cmd == "quit":
                channel.write(json.dumps({"ok": True, "vmhwm_mib": _read_vmhwm_mib()}) + "\n")
                channel.flush()
                return 0

            elif cmd == "check_loss":
                pred_np, pred_dig = _load_readonly(req["pred_path"])
                lab_np, lab_dig = _load_readonly(req["labels_path"])
                loss_mod = survival.CoxLoss()
                if not isinstance(loss_mod, torch.nn.Module):
                    raise TypeError("CoxLoss() is not a torch.nn.Module instance")
                pred_t = torch.tensor(pred_np, dtype=torch.float64)
                lab_t = torch.tensor(lab_np, dtype=torch.float64)
                val_fwd = loss_mod.forward(pred_t, lab_t)
                val_npll = loss_mod.neg_par_log_likelihood(pred_t, lab_t)
                if not isinstance(val_fwd, torch.Tensor) or not isinstance(val_npll, torch.Tensor):
                    raise TypeError("CoxLoss forward/neg_par_log_likelihood must return torch.Tensor")
                if val_fwd.numel() != 1 or val_npll.numel() != 1:
                    raise ValueError(f"CoxLoss outputs must be scalar/1-element tensors, got {tuple(val_fwd.shape)} and {tuple(val_npll.shape)}")
                f_fwd = float(val_fwd.detach().cpu().reshape(()).item())
                f_npll = float(val_npll.detach().cpu().reshape(()).item())
                if not (np.isfinite(f_fwd) and np.isfinite(f_npll)):
                    raise ValueError("Non-finite CoxLoss output")
                if _arr_digest(pred_np) != pred_dig or _arr_digest(lab_np) != lab_dig:
                    raise ValueError("Input arrays mutated during check_loss")
                channel.write(json.dumps({"ok": True, "forward": f_fwd, "npll": f_npll, "vmhwm_mib": _read_vmhwm_mib()}) + "\n")
                channel.flush()

            elif cmd == "restore":
                c_arr, c_dig = _load_readonly(req["central_path"])
                l_arr, l_dig = _load_readonly(req["local_path"])
                x_arr, x_dig = _load_readonly(req["x_path"])

                if has_joint:
                    y = survival.restore_joint(c_arr, l_arr, x_arr)
                    if not isinstance(y, np.ndarray) or y.dtype != np.float64:
                        raise TypeError(f"restore_joint must return np.float64 ndarray, got {type(y)} {getattr(y, 'dtype', None)}")
                    if y.shape != x_arr.shape:
                        raise ValueError(f"restore_joint shape mismatch: {y.shape} vs {x_arr.shape}")
                    if _arr_digest(c_arr) != c_dig or _arr_digest(l_arr) != l_dig or _arr_digest(x_arr) != x_dig:
                        raise ValueError("restore_joint mutated read-only input array")
                elif has_single:
                    outs = []
                    for m in range(3):
                        cm = np.ascontiguousarray(c_arr[:, m, :], dtype=np.float64)
                        lm = np.ascontiguousarray(l_arr[:, m, :], dtype=np.float64)
                        xm = np.ascontiguousarray(x_arr[:, m, :], dtype=np.float64)
                        cm_dig, lm_dig, xm_dig = _arr_digest(cm), _arr_digest(lm), _arr_digest(xm)
                        cm.flags.writeable = False
                        lm.flags.writeable = False
                        xm.flags.writeable = False
                        ym = survival.restore(cm, lm, xm)
                        if not isinstance(ym, np.ndarray) or ym.dtype != np.float64:
                            raise TypeError(f"restore must return np.float64 ndarray, got {type(ym)} {getattr(ym, 'dtype', None)}")
                        if ym.shape != xm.shape:
                            raise ValueError(f"restore stream {m} shape mismatch: {ym.shape} vs {xm.shape}")
                        if _arr_digest(cm) != cm_dig or _arr_digest(lm) != lm_dig or _arr_digest(xm) != xm_dig:
                            raise ValueError(f"restore stream {m} mutated read-only input array")
                        if not np.array_equal(np.isnan(ym), np.isnan(xm)):
                            raise ValueError(f"restore stream {m} altered NaN mask")
                        obs_m = ~np.isnan(xm)
                        vals_m = ym[obs_m]
                        if not np.all(np.isfinite(vals_m)):
                            raise ValueError(f"restore stream {m} produced non-finite observed values")
                        if np.any(vals_m < -12.0) or np.any(vals_m > 12.0):
                            raise ValueError(f"restore stream {m} produced values outside [-12, 12]")
                        outs.append(ym)
                    y = np.stack(outs, axis=1)
                else:
                    raise AttributeError("Neither restore_joint nor restore found in survival module")

                if not np.array_equal(np.isnan(y), np.isnan(x_arr)):
                    raise ValueError("Restored array altered NaN support")
                obs = ~np.isnan(x_arr)
                vals = y[obs]
                if not np.all(np.isfinite(vals)):
                    raise ValueError("Restored array has non-finite observed entries")
                if np.any(vals < -12.0) or np.any(vals > 12.0):
                    raise ValueError(f"Restored values out of [-12, 12]: min={vals.min():.4f}, max={vals.max():.4f}")

                np.save(req["out_path"], np.ascontiguousarray(y, dtype=np.float64))
                channel.write(json.dumps({"ok": True, "mode": "joint" if has_joint else "single", "vmhwm_mib": _read_vmhwm_mib()}) + "\n")
                channel.flush()

            elif cmd == "calibrate":
                s_arr, s_dig = _load_readonly(req["score_path"])
                lab_arr, lab_dig = _load_readonly(req["labels_path"])
                res = survival.CoxLoss().calibrate(s_arr, lab_arr)
                if not isinstance(res, (tuple, list)) or len(res) != 2:
                    raise TypeError("calibrate must return a 2-tuple (b, h)")
                b_raw, h_raw = res
                if np.ndim(b_raw) != 0:
                    raise ValueError(f"b must be scalar, got ndim={np.ndim(b_raw)}")
                b_val = float(b_raw)
                h_arr = np.asarray(h_raw, dtype=np.float64)
                if h_arr.shape != (3,):
                    raise ValueError(f"h must have shape (3,), got {h_arr.shape}")
                if not np.isfinite(b_val) or not np.all(np.isfinite(h_arr)):
                    raise ValueError("calibrate returned non-finite b or h")
                if _arr_digest(s_arr) != s_dig or _arr_digest(lab_arr) != lab_dig:
                    raise ValueError("calibrate mutated read-only input array")
                channel.write(json.dumps({"ok": True, "b": b_val, "h": h_arr.tolist(), "vmhwm_mib": _read_vmhwm_mib()}) + "\n")
                channel.flush()

            else:
                raise ValueError(f"Unknown worker command: {cmd}")

        except Exception as exc:
            channel.write(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}", "tb": traceback.format_exc(), "vmhwm_mib": _read_vmhwm_mib()}) + "\n")
            channel.flush()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
