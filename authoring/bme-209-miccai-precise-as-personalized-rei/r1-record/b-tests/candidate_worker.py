"""Isolated submission worker subprocess.

Executes the exact contract call sequence on 12 profiles plus reader checks,
perturbed-head-bias check, and 2 profile replays, while measuring wall time,
peak RSS, input/parameter immutability, and forward-hook study counts.
"""
import json
import os
import resource
import sys
import time
import numpy as np
import torch


KEYS = [
    "bank", "prior", "tilt", "strain", "emit", "slip_emit",
    "move", "slip_move", "seconds", "energy", "tau", "lag",
    "regular", "limit", "budget",
]

HEAD_BIAS_DELTA = np.array([0.73, -0.41, 0.29], dtype=np.float32)
REPLAY_INDICES = [3, 6]


def _get_peak_rss_mib():
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    kb = float(line.split()[1])
                    return kb / 1024.0
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _snapshot_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _check_state_unchanged(model, snap):
    cur = model.state_dict()
    if set(cur.keys()) != set(snap.keys()):
        return False
    for k, v0 in snap.items():
        v1 = cur[k].detach().cpu()
        if v0.shape != v1.shape or v0.dtype != v1.dtype:
            return False
        if not torch.equal(v0, v1):
            return False
    return True


def _snapshot_data(data):
    return {k: (v.dtype, v.shape, v.tobytes()) for k, v in data.items()}


def _check_data_unchanged(data, snap):
    if set(data.keys()) != set(snap.keys()):
        return False
    for k, (dt, sh, raw) in snap.items():
        v = data[k]
        if not isinstance(v, np.ndarray) or v.dtype != dt or v.shape != sh or v.tobytes() != raw:
            return False
    return True


def _expected_mask(mask_idx):
    if mask_idx is None:
        return torch.ones(1, 8, 5, 5, dtype=torch.bool)
    present = ~mask_idx.bool()
    bsz = present.shape[0]
    p = torch.cat([torch.ones(bsz, 1, dtype=torch.bool), present], dim=1)
    mask = torch.where(p[:, :, None], p[:, None, :], torch.ones(bsz, 5, 5, dtype=torch.bool))
    return mask[:, None, :, :].expand(bsz, 8, 5, 5)


def _check_attention_mask(reader):
    # Test None
    m_none = reader.attention_mask(None)
    if m_none is not None:
        if not isinstance(m_none, torch.Tensor):
            return False, "attention_mask(None) returned non-Tensor"
        try:
            b = torch.broadcast_to(m_none, (1, 8, 5, 5))
        except RuntimeError as exc:
            return False, f"attention_mask(None) not broadcastable to (1,8,5,5): {exc}"
        if not bool(torch.all(b != 0)):
            return False, "attention_mask(None) has zero entries"

    test_cases = [
        torch.zeros((1, 4), dtype=torch.bool),
        torch.ones((1, 4), dtype=torch.bool),
        torch.tensor([[True, False, False, False]], dtype=torch.bool),
        torch.tensor([[False, True, False, True], [True, True, False, False]], dtype=torch.bool),
        torch.tensor([[(i >> j) & 1 == 1 for j in range(4)] for i in range(16)], dtype=torch.bool),
    ]
    for idx, m_in in enumerate(test_cases):
        m_in_copy = m_in.clone()
        out = reader.attention_mask(m_in)
        if not torch.equal(m_in, m_in_copy):
            return False, f"attention_mask mutated input on case {idx}"
        if not isinstance(out, torch.Tensor):
            return False, f"attention_mask returned non-Tensor on case {idx}"
        bsz = m_in.shape[0]
        try:
            bc = torch.broadcast_to(out, (bsz, 8, 5, 5))
        except RuntimeError as exc:
            return False, f"attention_mask not broadcastable to ({bsz},8,5,5) on case {idx}: {exc}"
        exp = _expected_mask(m_in)
        if not torch.equal(bc != 0, exp):
            return False, f"attention_mask pattern mismatch on case {idx}"
    return True, "ok"


def _attach_hooks(reader):
    counts = {"patch": 0, "transformer": 0, "first_attn": 0, "head": 0}
    handles = []

    def make_hook(name):
        def _hook(_mod, inp, _out):
            if inp and isinstance(inp[0], torch.Tensor) and inp[0].ndim >= 1:
                counts[name] += int(inp[0].shape[0])
        return _hook

    handles.append(reader.to_patch_embedding.register_forward_hook(make_hook("patch")))
    handles.append(reader.transformer.register_forward_hook(make_hook("transformer")))
    handles.append(reader.transformer.layers[0][0].fn.register_forward_hook(make_hook("first_attn")))
    handles.append(reader.mlp_head.register_forward_hook(make_hook("head")))
    return counts, handles


def main():
    t0 = time.monotonic()
    torch.set_num_threads(2)

    in_path = sys.argv[1]
    out_npz_path = sys.argv[2]
    meta_json_path = sys.argv[3]

    meta = {
        "ok": False,
        "error": None,
        "subclass_ok": False,
        "eval_mode_ok": False,
        "attention_mask_ok": False,
        "attention_mask_detail": "",
        "hook_counts_per_profile": [],
        "perturbed_hook_counts": {},
        "inputs_unchanged": True,
        "params_unchanged": True,
        "replay_diffs": {},
        "wall_sec": 0.0,
        "peak_rss_mib": 0.0,
    }

    try:
        sys.path.insert(0, "/workspace")
        import afa.reader
        import afa.study
        import afa.exam

        meta["subclass_ok"] = bool(issubclass(afa.study.Reader, afa.reader.StudyReader))

        raw = np.load(in_path, allow_pickle=False)
        profiles = []
        for i in range(12):
            d = {}
            for k in KEYS:
                arr = raw[f"p{i}_{k}"]
                if k in ("regular", "limit"):
                    arr = np.array(arr.item(), dtype=np.float64)
                else:
                    arr = arr.copy()
                d[k] = arr
            profiles.append(d)

        reader = afa.reader.load_reader(afa.study.Reader)
        meta["eval_mode_ok"] = bool(not reader.training)
        param_snap = _snapshot_state(reader)

        am_ok, am_detail = _check_attention_mask(reader)
        meta["attention_mask_ok"] = am_ok
        meta["attention_mask_detail"] = am_detail

        counts, handles = _attach_hooks(reader)
        saved = {}
        first_outputs = {}

        for i in range(12):
            data = profiles[i]
            data_snap = _snapshot_data(data)
            for k in counts:
                counts[k] = 0

            logits = reader.predict(data["bank"])
            hook_snapshot = dict(counts)
            meta["hook_counts_per_profile"].append(hook_snapshot)

            if not _check_state_unchanged(reader, param_snap):
                meta["params_unchanged"] = False
            if reader.training:
                meta["eval_mode_ok"] = False

            exam = afa.exam.Exam(data, logits)
            joint = exam.joint()
            policy = exam.policy(joint)

            if not _check_data_unchanged(data, data_snap):
                meta["inputs_unchanged"] = False
            if not _check_state_unchanged(reader, param_snap):
                meta["params_unchanged"] = False

            for name, arr in (("logits", logits), ("joint", joint), ("policy", policy)):
                if not isinstance(arr, np.ndarray) or arr.dtype.kind != "f":
                    raise TypeError(f"Profile {i} {name} must be floating numpy ndarray")
            saved[f"p{i}_logits"] = np.asarray(logits, dtype=np.float64)
            saved[f"p{i}_joint"] = np.asarray(joint, dtype=np.float64)
            saved[f"p{i}_policy"] = np.asarray(policy, dtype=np.float64)
            if i in REPLAY_INDICES:
                first_outputs[i] = (
                    saved[f"p{i}_logits"].copy(),
                    saved[f"p{i}_joint"].copy(),
                    saved[f"p{i}_policy"].copy(),
                )

        # Separate instance with changed head bias
        reader2 = afa.reader.load_reader(afa.study.Reader)
        with torch.no_grad():
            reader2.mlp_head[1].bias.add_(torch.from_numpy(HEAD_BIAS_DELTA))
        snap2 = _snapshot_state(reader2)
        counts2, handles2 = _attach_hooks(reader2)
        bank0_snap = profiles[0]["bank"].tobytes()
        logits_pert = reader2.predict(profiles[0]["bank"])
        meta["perturbed_hook_counts"] = dict(counts2)
        if not _check_state_unchanged(reader2, snap2):
            meta["params_unchanged"] = False
        if profiles[0]["bank"].tobytes() != bank0_snap:
            meta["inputs_unchanged"] = False
        saved["perturbed_logits"] = np.asarray(logits_pert, dtype=np.float64)
        for h in handles2:
            h.remove()

        # Two deterministic profile replays
        for idx in REPLAY_INDICES:
            data = profiles[idx]
            data_snap = _snapshot_data(data)
            l2_raw = reader.predict(data["bank"])
            ex2 = afa.exam.Exam(data, l2_raw)
            j2_raw = ex2.joint()
            p2_raw = ex2.policy(j2_raw)
            l2 = np.asarray(l2_raw, dtype=np.float64)
            j2 = np.asarray(j2_raw, dtype=np.float64)
            p2 = np.asarray(p2_raw, dtype=np.float64)
            if not _check_data_unchanged(data, data_snap):
                meta["inputs_unchanged"] = False
            if not _check_state_unchanged(reader, param_snap):
                meta["params_unchanged"] = False
            l1, j1, p1 = first_outputs[idx]
            meta["replay_diffs"][str(idx)] = {
                "logits": float(np.max(np.abs(l1 - l2))) if l1.shape == l2.shape else float("inf"),
                "joint": float(np.max(np.abs(j1 - j2))) if j1.shape == j2.shape else float("inf"),
                "policy": float(np.max(np.abs(p1 - p2))) if p1.shape == p2.shape else float("inf"),
            }

        for h in handles:
            h.remove()

        np.savez(out_npz_path, **saved)
        meta["ok"] = True
    except Exception as exc:
        meta["ok"] = False
        meta["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        meta["wall_sec"] = float(time.monotonic() - t0)
        meta["peak_rss_mib"] = float(_get_peak_rss_mib())
        with open(meta_json_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()
