"""Isolated single-worker candidate harness with upstream execution & immutability hooks."""
import copy
import inspect
import json
import os
import pickle
import resource
import sys
import time
import traceback

import numpy as np
import torch as th


def _peak_rss_mib():
    rss_ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    rss_hwm = float(line.split()[1]) / 1024.0
                    return max(rss_ru, rss_hwm)
    except OSError:
        pass
    return rss_ru


class ExecutionTracer:
    """Instrument model, encoder, and diffusion samplers to verify genuine upstream execution."""

    def __init__(self, model, clock):
        self.model = model
        self.clock = clock
        self.reset()
        self._install()

    def reset(self):
        self.encoder_calls = 0
        self.encoder_rows = 0
        self.encoder_bad = []
        self.rev_rows = {}
        self.rev_bad = []
        self.fwd_rows = {}
        self.fwd_bad = []
        self.net_rows = {}
        self.net_bad = []
        self.codes_meta = None
        self.atlas_meta = None

    def _install(self):
        tracer = self

        orig_enc_fwd = self.model.encoder.forward

        def wrapped_enc_fwd(x_start, *args, **kwargs):
            tracer.encoder_calls += 1
            if not isinstance(x_start, th.Tensor) or x_start.device.type != "cpu" or x_start.ndim != 2 or x_start.shape[1] != 24:
                tracer.encoder_bad.append("encoder input shape/device mismatch")
            else:
                tracer.encoder_rows += int(x_start.shape[0])
            return orig_enc_fwd(x_start, *args, **kwargs)

        self.model.encoder.forward = wrapped_enc_fwd

        orig_traj = self.model.encoder.trajectory_codes

        def wrapped_traj(start, finish, levels):
            out = orig_traj(start, finish, levels)
            tracer.codes_meta = (
                isinstance(out, th.Tensor),
                out.device.type if isinstance(out, th.Tensor) else None,
                str(out.dtype) if isinstance(out, th.Tensor) else None,
                tuple(out.shape) if isinstance(out, th.Tensor) else None,
            )
            return out

        self.model.encoder.trajectory_codes = wrapped_traj

        orig_net_fwd = self.model.forward

        def wrapped_net_fwd(x, timesteps=None, **model_kwargs):
            if not isinstance(timesteps, th.Tensor) or timesteps.dtype != th.int64 or timesteps.device.type != "cpu":
                tracer.net_bad.append(f"model timesteps must be CPU int64 tensor, got {type(timesteps)}/{getattr(timesteps, 'dtype', None)}")
            elif "z_mod" not in model_kwargs or model_kwargs["z_mod"] is None:
                tracer.net_bad.append("model called without z_mod")
            else:
                vals, cnts = th.unique(timesteps, return_counts=True)
                for v, c in zip(vals.tolist(), cnts.tolist()):
                    tracer.net_rows[int(v)] = tracer.net_rows.get(int(v), 0) + int(c)
            return orig_net_fwd(x, timesteps=timesteps, **model_kwargs)

        self.model.forward = wrapped_net_fwd

        orig_rev = self.clock.ddim_reverse_sample
        sig_rev = inspect.signature(orig_rev)

        def wrapped_rev(*args, **kwargs):
            bound = sig_rev.bind(*args, **kwargs)
            bound.apply_defaults()
            t = bound.arguments["t"]
            if not isinstance(t, th.Tensor) or t.dtype != th.int64 or t.device.type != "cpu":
                tracer.rev_bad.append("ddim_reverse_sample t must be CPU int64 tensor")
            else:
                vals, cnts = th.unique(t, return_counts=True)
                for v, c in zip(vals.tolist(), cnts.tolist()):
                    tracer.rev_rows[int(v)] = tracer.rev_rows.get(int(v), 0) + int(c)
            if bound.arguments["clip_denoised"] is not False:
                tracer.rev_bad.append("ddim_reverse_sample clip_denoised must be False")
            if bound.arguments["denoised_fn"] is not None:
                tracer.rev_bad.append("ddim_reverse_sample denoised_fn must be None")
            if float(bound.arguments["eta"]) != 0.0:
                tracer.rev_bad.append("ddim_reverse_sample eta must be 0.0")
            return orig_rev(*args, **kwargs)

        self.clock.ddim_reverse_sample = wrapped_rev

        orig_fwd = self.clock.ddim_sample
        sig_fwd = inspect.signature(orig_fwd)

        def wrapped_fwd(*args, **kwargs):
            bound = sig_fwd.bind(*args, **kwargs)
            bound.apply_defaults()
            t = bound.arguments["t"]
            if not isinstance(t, th.Tensor) or t.dtype != th.int64 or t.device.type != "cpu":
                tracer.fwd_bad.append("ddim_sample t must be CPU int64 tensor")
            else:
                vals, cnts = th.unique(t, return_counts=True)
                for v, c in zip(vals.tolist(), cnts.tolist()):
                    tracer.fwd_rows[int(v)] = tracer.fwd_rows.get(int(v), 0) + int(c)
            if bound.arguments["clip_denoised"] is not False:
                tracer.fwd_bad.append("ddim_sample clip_denoised must be False")
            if bound.arguments["denoised_fn"] is not None:
                tracer.fwd_bad.append("ddim_sample denoised_fn must be None")
            if bound.arguments["cond_fn"] is not None:
                tracer.fwd_bad.append("ddim_sample cond_fn must be None")
            if float(bound.arguments["eta"]) != 0.0:
                tracer.fwd_bad.append("ddim_sample eta must be 0.0")
            return orig_fwd(*args, **kwargs)

        self.clock.ddim_sample = wrapped_fwd

        orig_atlas = self.clock.atlas

        def wrapped_atlas(model, start, codes):
            out = orig_atlas(model, start, codes)
            tracer.atlas_meta = (
                isinstance(out, th.Tensor),
                out.device.type if isinstance(out, th.Tensor) else None,
                str(out.dtype) if isinstance(out, th.Tensor) else None,
                tuple(out.shape) if isinstance(out, th.Tensor) else None,
            )
            return out

        self.clock.atlas = wrapped_atlas

    def check(self, N):
        errors = []
        errors.extend(self.encoder_bad[:3])
        errors.extend(self.rev_bad[:3])
        errors.extend(self.fwd_bad[:3])
        errors.extend(self.net_bad[:3])
        if self.encoder_calls < 1 or self.encoder_rows < 6 * N:
            errors.append(f"encoder forward insufficient: calls={self.encoder_calls}, rows={self.encoder_rows}, expected>={6*N}")
        if self.codes_meta != (True, "cpu", "torch.float32", (3 * N, 11, 60)):
            errors.append(f"trajectory_codes meta invalid: {self.codes_meta}")
        if self.atlas_meta != (True, "cpu", "torch.float32", (3 * N, 11, 24)):
            errors.append(f"atlas meta invalid: {self.atlas_meta}")
        expected_rev = set(range(12))
        if set(self.rev_rows.keys()) != expected_rev:
            errors.append(f"ddim_reverse_sample indices mismatch: got {sorted(self.rev_rows.keys())}, expected 0..11")
        else:
            for j in range(12):
                if self.rev_rows[j] < 3 * N:
                    errors.append(f"ddim_reverse_sample rows at j={j} too few: {self.rev_rows[j]} < {3*N}")
                    break
        expected_fwd = set(range(13))
        if set(self.fwd_rows.keys()) != expected_fwd:
            errors.append(f"ddim_sample indices mismatch: got {sorted(self.fwd_rows.keys())}, expected 0..12")
        else:
            for j in range(13):
                if self.fwd_rows[j] < 33 * N:
                    errors.append(f"ddim_sample rows at j={j} too few: {self.fwd_rows[j]} < {33*N}")
                    break
        expected_net = {40 * j for j in range(13)}
        if set(self.net_rows.keys()) != expected_net:
            errors.append(f"model original times mismatch: got {sorted(self.net_rows.keys())}, expected 0..480 step 40")
        else:
            for j in range(12):
                if self.net_rows[40 * j] < 36 * N:
                    errors.append(f"model rows at t={40*j} too few: {self.net_rows[40*j]} < {36*N}")
                    break
            if self.net_rows[480] < 33 * N:
                errors.append(f"model rows at t=480 too few: {self.net_rows[480]} < {33*N}")
        return errors


def main():
    in_path, out_path = sys.argv[1], sys.argv[2]
    # Remove /tests from sys.path and put /workspace first
    sys.path = [p for p in sys.path if not p.startswith("/tests")]
    sys.path.insert(0, "/workspace")
    os.chdir("/workspace")

    t_start = time.perf_counter()
    report = {"ok": False, "error": None, "batches": {}, "replay_exact": False, "immutability_ok": False}

    try:
        import engine
        model, clock = engine.load()
        tracer = ExecutionTracer(model, clock)

        with open(in_path, "rb") as fh:
            payload = pickle.load(fh)

        for name, batch in payload["batches"]:
            N = int(batch["y"].shape[0])
            tracer.reset()
            t0 = time.perf_counter()
            atlas, cell, cap = engine.run(model, clock, batch)
            dt = time.perf_counter() - t0
            hook_errors = tracer.check(N)
            report["batches"][name] = {
                "atlas": np.asarray(atlas),
                "cell": np.asarray(cell),
                "capture": np.asarray(cap),
                "elapsed_sec": dt,
                "hook_errors": hook_errors,
            }

        # Identical-input bitwise determinism replay
        replay_name, replay_batch = payload["replay"]
        tracer.reset()
        atlas2, cell2, cap2 = engine.run(model, clock, replay_batch)
        first = report["batches"][replay_name]
        report["replay_hook_errors"] = tracer.check(int(replay_batch["y"].shape[0]))
        report["replay_exact"] = bool(
            np.array_equal(first["atlas"], np.asarray(atlas2))
            and np.array_equal(first["cell"], np.asarray(cell2))
            and np.array_equal(first["capture"], np.asarray(cap2))
        )

        # Direct clock.resolve input immutability check
        imm_profiles, imm_batch = payload["immutability"]
        prof_snap = imm_profiles.copy()
        batch_snap = {k: v.copy() for k, v in imm_batch.items()}
        keys_snap = list(imm_batch.keys())
        cell_i, cap_i = clock.resolve(imm_profiles, imm_batch)
        imm_ok = (
            np.array_equal(imm_profiles, prof_snap)
            and list(imm_batch.keys()) == keys_snap
            and all(np.array_equal(imm_batch[k], batch_snap[k]) for k in keys_snap)
        )
        report["immutability_ok"] = bool(imm_ok)
        report["immutability_out"] = {"cell": np.asarray(cell_i), "capture": np.asarray(cap_i)}
        report["ok"] = True
    except Exception:
        report["error"] = traceback.format_exc()

    report["wall_sec"] = time.perf_counter() - t_start
    report["peak_rss_mib"] = _peak_rss_mib()
    with open(out_path, "wb") as fh:
        pickle.dump(report, fh, protocol=pickle.HIGHEST_PROTOCOL)


if __name__ == "__main__":
    main()
