"""Isolated worker subprocess that runs the candidate workspace code with call-path hooks."""
import copy
import json
import os
import resource
import sys
import time
from collections import Counter

import numpy as np
import torch

sys.path.insert(0, "/workspace")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import engine
from diffusion import GaussianDiffusion
from network import EncoderMLPModel, MLPModel
from regimes import build_boundary_batches, build_immutability_batch, build_scored_regimes


class CallTracker:
    """Non-invasive instrumentation checking real execution through encoder, DDIM, and MLPModel."""

    def __init__(self, target_model, target_clock):
        self.target_model = target_model
        self.target_encoder = target_model.encoder
        self.target_clock = target_clock
        self.reset()

    def reset(self):
        self.enc_rows = []
        self.rev_counts = Counter()
        self.rev_j0_rows = []
        self.fwd_counts = Counter()
        self.net_counts = Counter()
        self.errors = []

    def install(self):
        orig_enc_fwd = EncoderMLPModel.forward
        orig_mlp_fwd = MLPModel.forward
        orig_rev = GaussianDiffusion.ddim_reverse_sample
        orig_fwd = GaussianDiffusion.ddim_sample
        tracker = self

        def hooked_enc_fwd(self_mod, x_start, label=None, drug_dose=None, control_feature=None):
            if self_mod is tracker.target_encoder:
                if isinstance(x_start, torch.Tensor) and x_start.ndim == 2 and x_start.shape[1] == 24:
                    tracker.enc_rows.append(x_start.detach().cpu().numpy().astype(np.float32, copy=True))
                else:
                    tracker.errors.append("encoder.forward received invalid x_start shape")
            return orig_enc_fwd(self_mod, x_start, label=label, drug_dose=drug_dose, control_feature=control_feature)

        def hooked_mlp_fwd(self_mod, x, timesteps=None, **model_kwargs):
            if self_mod is tracker.target_model:
                if not isinstance(timesteps, torch.Tensor) or timesteps.dtype != torch.int64:
                    tracker.errors.append(f"model.forward timesteps must be int64 tensor, got {type(timesteps)}/{getattr(timesteps, 'dtype', None)}")
                elif "z_mod" not in model_kwargs:
                    tracker.errors.append("model.forward missing z_mod kwarg")
                else:
                    ts_np = timesteps.detach().cpu().numpy().reshape(-1)
                    if ts_np.shape[0] != x.shape[0]:
                        tracker.errors.append("model.forward timesteps batch mismatch")
                    for val in ts_np.tolist():
                        tracker.net_counts[int(val)] += 1
            return orig_mlp_fwd(self_mod, x, timesteps=timesteps, **model_kwargs)

        def hooked_rev(self_clk, model, x, t, clip_denoised=False, denoised_fn=None, model_kwargs=None, eta=0.0):
            if self_clk is tracker.target_clock:
                if not isinstance(t, torch.Tensor) or t.dtype != torch.int64:
                    tracker.errors.append("ddim_reverse_sample t must be int64 tensor")
                if clip_denoised:
                    tracker.errors.append("ddim_reverse_sample clip_denoised must be False")
                if denoised_fn is not None:
                    tracker.errors.append("ddim_reverse_sample denoised_fn must be None")
                if float(eta) != 0.0:
                    tracker.errors.append("ddim_reverse_sample eta must be 0.0")
                if isinstance(t, torch.Tensor):
                    t_np = t.detach().cpu().numpy().reshape(-1)
                    for idx_r, val in enumerate(t_np.tolist()):
                        tracker.rev_counts[int(val)] += 1
                        if int(val) == 0 and isinstance(x, torch.Tensor) and x.ndim == 2 and x.shape[1] == 24:
                            tracker.rev_j0_rows.append(x[idx_r].detach().cpu().numpy().astype(np.float32, copy=True))
            return orig_rev(
                self_clk, model, x, t,
                clip_denoised=clip_denoised, denoised_fn=denoised_fn,
                model_kwargs=model_kwargs, eta=eta,
            )

        def hooked_fwd(self_clk, model, x, t, clip_denoised=False, denoised_fn=None, cond_fn=None, model_kwargs=None, eta=0.0):
            if self_clk is tracker.target_clock:
                if not isinstance(t, torch.Tensor) or t.dtype != torch.int64:
                    tracker.errors.append("ddim_sample t must be int64 tensor")
                if clip_denoised:
                    tracker.errors.append("ddim_sample clip_denoised must be False")
                if denoised_fn is not None:
                    tracker.errors.append("ddim_sample denoised_fn must be None")
                if cond_fn is not None:
                    tracker.errors.append("ddim_sample cond_fn must be None")
                if float(eta) != 0.0:
                    tracker.errors.append("ddim_sample eta must be 0.0")
                if isinstance(t, torch.Tensor):
                    t_np = t.detach().cpu().numpy().reshape(-1)
                    for val in t_np.tolist():
                        tracker.fwd_counts[int(val)] += 1
            return orig_fwd(
                self_clk, model, x, t,
                clip_denoised=clip_denoised, denoised_fn=denoised_fn,
                cond_fn=cond_fn, model_kwargs=model_kwargs, eta=eta,
            )

        EncoderMLPModel.forward = hooked_enc_fwd
        MLPModel.forward = hooked_mlp_fwd
        GaussianDiffusion.ddim_reverse_sample = hooked_rev
        GaussianDiffusion.ddim_sample = hooked_fwd

    def validate_batch(self, batch):
        N = batch["start"].shape[0]
        errs = list(self.errors)

        # 1. Encoder processed all 3N start and 3N finish rows
        if not self.enc_rows:
            errs.append("encoder.forward was never called")
        else:
            all_enc = np.concatenate(self.enc_rows, axis=0)
            req = np.concatenate(
                [batch["start"].reshape(3 * N, 24), batch["finish"].reshape(3 * N, 24)],
                axis=0,
            ).astype(np.float32)
            if all_enc.shape[0] < 6 * N:
                errs.append(f"encoder processed {all_enc.shape[0]} rows, expected >= {6 * N}")
            else:
                # Multiset match within 1e-6
                used = np.zeros(all_enc.shape[0], dtype=bool)
                missing = 0
                for row in req:
                    diffs = np.max(np.abs(all_enc - row[None, :]), axis=1)
                    diffs[used] = np.inf
                    best = int(np.argmin(diffs))
                    if diffs[best] <= 1e-6:
                        used[best] = True
                    else:
                        missing += 1
                if missing > 0:
                    errs.append(f"encoder missed {missing}/{6 * N} anchor rows")

        # 2. Reverse sampler at indices 0..11, 3N rows each, none outside 0..11
        bad_rev_keys = [k for k in self.rev_counts if k < 0 or k > 11]
        if bad_rev_keys:
            errs.append(f"ddim_reverse_sample called with invalid indices {bad_rev_keys}")
        for j in range(12):
            if self.rev_counts[j] < 3 * N:
                errs.append(f"ddim_reverse_sample j={j} processed {self.rev_counts[j]} < {3 * N}")
        # Verify j=0 input rows match start
        if len(self.rev_j0_rows) >= 3 * N:
            j0_arr = np.stack(self.rev_j0_rows, axis=0)
            req_s = batch["start"].reshape(3 * N, 24).astype(np.float32)
            used = np.zeros(j0_arr.shape[0], dtype=bool)
            miss_s = 0
            for row in req_s:
                diffs = np.max(np.abs(j0_arr - row[None, :]), axis=1)
                diffs[used] = np.inf
                best = int(np.argmin(diffs))
                if diffs[best] <= 1e-6:
                    used[best] = True
                else:
                    miss_s += 1
            if miss_s > 0:
                errs.append(f"ddim_reverse_sample j=0 missed {miss_s}/{3 * N} start rows")

        # 3. Forward sampler at indices 0..12, 33N rows each, none outside 0..12
        bad_fwd_keys = [k for k in self.fwd_counts if k < 0 or k > 12]
        if bad_fwd_keys:
            errs.append(f"ddim_sample called with invalid indices {bad_fwd_keys}")
        for j in range(13):
            if self.fwd_counts[j] < 33 * N:
                errs.append(f"ddim_sample j={j} processed {self.fwd_counts[j]} < {33 * N}")

        # 4. Network evaluated at original times 40j
        valid_ts = {40 * j for j in range(13)}
        bad_ts = [k for k in self.net_counts if k not in valid_ts]
        if bad_ts:
            errs.append(f"model.forward called with invalid timesteps {bad_ts}")
        for j in range(12):
            need = 36 * N
            if self.net_counts[40 * j] < need:
                errs.append(f"model.forward t={40 * j} processed {self.net_counts[40 * j]} < {need}")
        if self.net_counts[480] < 33 * N:
            errs.append(f"model.forward t=480 processed {self.net_counts[480]} < {33 * N}")

        return errs


def main():
    out_dir = sys.argv[1]
    os.makedirs(out_dir, exist_ok=True)
    t_start = time.perf_counter()

    model, clock = engine.load()
    tracker = CallTracker(model, clock)
    tracker.install()

    meta = {"batches": {}, "replay": {}, "immutability": {}}

    # 1. Three unscored boundary batches
    for name, batch in build_boundary_batches():
        tracker.reset()
        t0 = time.perf_counter()
        profiles, cell, capture = engine.run(model, clock, batch)
        dt = time.perf_counter() - t0
        hook_errs = tracker.validate_batch(batch)
        np.savez(
            os.path.join(out_dir, f"{name}.npz"),
            profiles=np.asarray(profiles),
            cell=np.asarray(cell),
            capture=np.asarray(capture),
        )
        meta["batches"][name] = {"kind": "boundary", "wall_sec": dt, "hook_errors": hook_errs}

    # 2. Six scored plates
    scored = build_scored_regimes()
    replay_target_name = None
    replay_target_batch = None
    for idx, (name, batch) in enumerate(scored):
        tracker.reset()
        t0 = time.perf_counter()
        profiles, cell, capture = engine.run(model, clock, batch)
        dt = time.perf_counter() - t0
        hook_errs = tracker.validate_batch(batch)
        np.savez(
            os.path.join(out_dir, f"{name}.npz"),
            profiles=np.asarray(profiles),
            cell=np.asarray(cell),
            capture=np.asarray(capture),
        )
        meta["batches"][name] = {"kind": "scored", "wall_sec": dt, "hook_errors": hook_errs}
        if idx == 2:  # R3_reversing_flow_uptake
            replay_target_name = name
            replay_target_batch = copy.deepcopy(batch)
            first_out = (
                np.asarray(profiles).copy(),
                np.asarray(cell).copy(),
                np.asarray(capture).copy(),
            )

    # 3. Identical-input replay of a scored plate
    tracker.reset()
    t0 = time.perf_counter()
    p2, c2, h2 = engine.run(model, clock, replay_target_batch)
    dt = time.perf_counter() - t0
    hook_errs = tracker.validate_batch(replay_target_batch)
    p2, c2, h2 = np.asarray(p2), np.asarray(c2), np.asarray(h2)
    meta["replay"] = {
        "target": replay_target_name,
        "wall_sec": dt,
        "hook_errors": hook_errs,
        "profiles_bitwise_equal": bool(np.array_equal(first_out[0], p2) and first_out[0].dtype == p2.dtype),
        "cell_bitwise_equal": bool(np.array_equal(first_out[1], c2) and first_out[1].dtype == c2.dtype),
        "capture_bitwise_equal": bool(np.array_equal(first_out[2], h2) and first_out[2].dtype == h2.dtype),
    }

    # 4. Direct resolve call on an unscored plate for input immutability
    imm_name, imm_batch = build_immutability_batch()
    # Obtain valid profiles via reference or fresh forward without touching imm_batch
    start_t = torch.from_numpy(imm_batch["start"]).flatten(0, 1)
    finish_t = torch.from_numpy(imm_batch["finish"]).flatten(0, 1)
    with torch.no_grad():
        codes_t = model.encoder.trajectory_codes(start_t, finish_t, 11)
        prof_t = clock.atlas(model, start_t, codes_t)
    prof_in = prof_t.numpy().reshape(imm_batch["start"].shape[0], 3, 11, 24).astype(np.float64)
    prof_orig = prof_in.copy()
    batch_orig = {k: v.copy() for k, v in imm_batch.items()}

    t0 = time.perf_counter()
    c_imm, h_imm = clock.resolve(prof_in, imm_batch)
    dt = time.perf_counter() - t0

    mutated = []
    if not (np.array_equal(prof_in, prof_orig) and prof_in.dtype == prof_orig.dtype and prof_in.shape == prof_orig.shape):
        mutated.append("profiles")
    if set(imm_batch.keys()) != set(batch_orig.keys()):
        mutated.append("batch_keys")
    else:
        for k, orig_v in batch_orig.items():
            cur_v = imm_batch[k]
            if not (isinstance(cur_v, np.ndarray) and cur_v.dtype == orig_v.dtype and cur_v.shape == orig_v.shape and np.array_equal(cur_v, orig_v)):
                mutated.append(f"batch[{k}]")

    np.savez(
        os.path.join(out_dir, f"{imm_name}.npz"),
        profiles=prof_orig,
        cell=np.asarray(c_imm),
        capture=np.asarray(h_imm),
    )
    meta["immutability"] = {
        "name": imm_name,
        "wall_sec": dt,
        "mutated_fields": mutated,
    }

    total_wall = time.perf_counter() - t_start
    ru = resource.getrusage(resource.RUSAGE_SELF)
    peak_rss_mib = float(ru.ru_maxrss) / 1024.0
    meta["worker_wall_sec"] = total_wall
    meta["peak_rss_mib"] = peak_rss_mib

    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()
