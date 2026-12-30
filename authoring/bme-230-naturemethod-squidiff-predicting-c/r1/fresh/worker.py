"""Single isolated Python worker executing /workspace candidate code."""
import hashlib
import pickle
import resource
import sys
import time
import numpy as np
import torch as th


def _snapshot_batch(batch):
    return {k: hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for k, v in batch.items()}


def _clone_batch(batch):
    return {k: np.array(v, copy=True) for k, v in batch.items()}


def _install_hooks(network_mod, diffusion_mod):
    state = {
        "encoder_calls": 0,
        "rev_calls": 0,
        "rev_indices": set(),
        "rev_all_int64": True,
        "fwd_calls": 0,
        "fwd_indices": set(),
        "fwd_all_int64": True,
        "model_calls": 0,
        "model_times": set(),
        "model_all_int64": True,
        "model_all_zmod": True,
    }

    def reset():
        state["encoder_calls"] = 0
        state["rev_calls"] = 0
        state["rev_indices"] = set()
        state["rev_all_int64"] = True
        state["fwd_calls"] = 0
        state["fwd_indices"] = set()
        state["fwd_all_int64"] = True
        state["model_calls"] = 0
        state["model_times"] = set()
        state["model_all_int64"] = True
        state["model_all_zmod"] = True

    def snapshot():
        return {
            "encoder_calls": state["encoder_calls"],
            "rev_calls": state["rev_calls"],
            "rev_indices": sorted(state["rev_indices"]),
            "rev_all_int64": state["rev_all_int64"],
            "fwd_calls": state["fwd_calls"],
            "fwd_indices": sorted(state["fwd_indices"]),
            "fwd_all_int64": state["fwd_all_int64"],
            "model_calls": state["model_calls"],
            "model_times": sorted(state["model_times"]),
            "model_all_int64": state["model_all_int64"],
            "model_all_zmod": state["model_all_zmod"],
        }

    orig_enc_fwd = network_mod.EncoderMLPModel.forward
    orig_mlp_fwd = network_mod.MLPModel.forward
    orig_rev = diffusion_mod.GaussianDiffusion.ddim_reverse_sample
    orig_fwd = diffusion_mod.GaussianDiffusion.ddim_sample

    def wrapped_enc_fwd(self, *args, **kwargs):
        state["encoder_calls"] += 1
        return orig_enc_fwd(self, *args, **kwargs)

    def wrapped_mlp_fwd(self, x, timesteps=None, **model_kwargs):
        state["model_calls"] += 1
        if not isinstance(timesteps, th.Tensor) or timesteps.dtype != th.int64:
            state["model_all_int64"] = False
        else:
            vals = th.unique(timesteps.detach().cpu()).tolist()
            state["model_times"].update(int(v) for v in vals)
        if "z_mod" not in model_kwargs or model_kwargs["z_mod"] is None:
            state["model_all_zmod"] = False
        return orig_mlp_fwd(self, x, timesteps=timesteps, **model_kwargs)

    def wrapped_rev(self, model, x, t, *args, **kwargs):
        state["rev_calls"] += 1
        if not isinstance(t, th.Tensor) or t.dtype != th.int64:
            state["rev_all_int64"] = False
        else:
            vals = th.unique(t.detach().cpu()).tolist()
            state["rev_indices"].update(int(v) for v in vals)
        return orig_rev(self, model, x, t, *args, **kwargs)

    def wrapped_fwd(self, model, x, t, *args, **kwargs):
        state["fwd_calls"] += 1
        if not isinstance(t, th.Tensor) or t.dtype != th.int64:
            state["fwd_all_int64"] = False
        else:
            vals = th.unique(t.detach().cpu()).tolist()
            state["fwd_indices"].update(int(v) for v in vals)
        return orig_fwd(self, model, x, t, *args, **kwargs)

    network_mod.EncoderMLPModel.forward = wrapped_enc_fwd
    network_mod.MLPModel.forward = wrapped_mlp_fwd
    diffusion_mod.GaussianDiffusion.ddim_reverse_sample = wrapped_rev
    diffusion_mod.GaussianDiffusion.ddim_sample = wrapped_fwd
    return reset, snapshot


def main():
    in_path, out_path = sys.argv[1], sys.argv[2]
    t0 = time.perf_counter()

    with open(in_path, "rb") as f:
        payload = pickle.load(f)

    sys.path.insert(0, "/workspace")
    import network
    import diffusion
    import engine

    reset_hooks, snap_hooks = _install_hooks(network, diffusion)
    model, clock = engine.load()

    out = {
        "edge": {},
        "regimes": {},
        "determinism_ok": False,
        "resolve_profiles_unmutated": False,
        "elapsed_sec": 0.0,
        "peak_rss_kib": 0,
    }

    # Edge cases first
    for name, batch in payload["edge"]:
        b_copy = _clone_batch(batch)
        before = _snapshot_batch(b_copy)
        reset_hooks()
        prof, cell, cap = engine.run(model, clock, b_copy)
        after = _snapshot_batch(b_copy)
        hooks = snap_hooks()
        entry = {
            "atlas": np.asarray(prof),
            "cell": np.asarray(cell),
            "capture": np.asarray(cap),
            "hooks": hooks,
            "inputs_unmutated": (before == after),
        }
        if name == "edge_determinism":
            b_copy2 = _clone_batch(batch)
            reset_hooks()
            prof2, cell2, cap2 = engine.run(model, clock, b_copy2)
            out["determinism_ok"] = bool(
                np.array_equal(prof, prof2)
                and np.array_equal(cell, cell2)
                and np.array_equal(cap, cap2)
            )
            # Direct resolve profiles immutability check
            p_check = np.array(prof, dtype=np.float64, copy=True)
            p_hash_before = hashlib.sha256(p_check.tobytes()).hexdigest()
            b_check = _clone_batch(batch)
            b_hash_before = _snapshot_batch(b_check)
            clock.resolve(p_check, b_check)
            p_hash_after = hashlib.sha256(p_check.tobytes()).hexdigest()
            b_hash_after = _snapshot_batch(b_check)
            out["resolve_profiles_unmutated"] = bool(
                p_hash_before == p_hash_after and b_hash_before == b_hash_after
            )
        out["edge"][name] = entry

    # All six scored regimes
    for name, batch in payload["regimes"]:
        b_copy = _clone_batch(batch)
        before = _snapshot_batch(b_copy)
        reset_hooks()
        prof, cell, cap = engine.run(model, clock, b_copy)
        after = _snapshot_batch(b_copy)
        out["regimes"][name] = {
            "atlas": np.asarray(prof),
            "cell": np.asarray(cell),
            "capture": np.asarray(cap),
            "hooks": snap_hooks(),
            "inputs_unmutated": (before == after),
        }

    out["elapsed_sec"] = float(time.perf_counter() - t0)
    out["peak_rss_kib"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

    with open(out_path, "wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)


if __name__ == "__main__":
    main()
