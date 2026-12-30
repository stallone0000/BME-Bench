"""Isolated candidate worker process for BME-146 verification.

Imports frozen pipeline modules first to detect import-time monkey-patching,
attaches native PyTorch forward hooks, checks input & model state integrity,
and executes all candidate calls requested by grader.py.
"""
from __future__ import annotations

import os
import pickle
import resource
import sys
import traceback
import numpy as np
import torch


def _snapshot_state(panel) -> dict[str, np.ndarray]:
    return {k: v.detach().cpu().numpy().copy() for k, v in panel.state_dict().items()}


def _state_equal(s1: dict[str, np.ndarray], s2: dict[str, np.ndarray]) -> bool:
    if set(s1.keys()) != set(s2.keys()):
        return False
    for k in s1:
        if not np.array_equal(s1[k], s2[k]):
            return False
    return True


def _check_immutability(fn, *args):
    arrays = [
        x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else x
        for x in args
        if isinstance(x, (np.ndarray, torch.Tensor))
    ]
    before = [a.copy() for a in arrays]
    res = fn(*args)
    mutated = any(not np.array_equal(b, a) for b, a in zip(before, arrays))
    return res, mutated


def _make_causal_stream(images_np: np.ndarray, charts_np: np.ndarray, labels_np: np.ndarray, num_days: int, feedback_lag: int):
    """Closure-backed causal stream hiding future/unacquired/unreleased data from attributes."""
    imgs_t = [torch.from_numpy(images_np[d].copy()) for d in range(num_days)]
    charts_t = [torch.from_numpy(charts_np[d].copy()) for d in range(num_days)]
    ys_np = [labels_np[d].astype(np.int64, copy=True) for d in range(num_days)]
    state = {
        "expected_day": 0,
        "observed_day": -1,
        "acquired_days": set(),
        "revealed_days": set(),
        "order_violations": [],
    }

    class _StrictStream:
        def observe_charts(self, day: int):
            day = int(day)
            if day != state["expected_day"]:
                state["order_violations"].append(f"observe_charts({day}) expected {state['expected_day']}")
            state["observed_day"] = day
            state["expected_day"] = day + 1
            return charts_t[day].clone()

        def acquire_images(self, day: int, mask):
            day = int(day)
            if day != state["observed_day"] or day in state["acquired_days"]:
                state["order_violations"].append(f"invalid acquire_images({day})")
            state["acquired_days"].add(day)
            idx = np.flatnonzero(np.asarray(mask, dtype=bool))
            return imgs_t[day][idx].clone()

        def reveal_feedback(self, past_day: int):
            past_day = int(past_day)
            expected_past = state["expected_day"] - int(feedback_lag)
            if past_day != expected_past or past_day < 0 or past_day in state["revealed_days"]:
                state["order_violations"].append(f"invalid reveal_feedback({past_day}) expected {expected_past}")
            state["revealed_days"].add(past_day)
            return ys_np[past_day].copy()

    return _StrictStream(), state


def _attach_hooks(panel, counter: dict[str, int]):
    handles = []
    for name, mod in (
        ("fixed", panel.fixed),
        ("chart", panel.chart),
        ("photo", panel.photo),
        ("early", panel.early),
        ("joint", panel.joint),
    ):
        def _make_hook(n):
            def _hook(_m, _inp, _out):
                counter[n] += 1
            return _hook
        handles.append(mod.register_forward_hook(_make_hook(name)))
    return handles


def _remove_hooks(handles):
    for h in handles:
        h.remove()


def run_worker(in_path: str, out_path: str) -> None:
    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")

    # 1. Import frozen model/panel modules FIRST before candidate modules
    import src.models as m_models
    import src.panel as m_panel

    orig_identities = {
        "Panel.forward": m_panel.Panel.forward,
        "Panel.predict": m_panel.Panel.predict,
        "Camera.forward": m_panel.Camera.forward,
        "Classifier.forward": m_models.Classifier.forward,
        "ImageTabularClassifier.forward": m_models.ImageTabularClassifier.forward,
        "late_fusion_predict_prob": m_panel.late_fusion_predict_prob,
    }

    # 2. Import frozen review + candidate modules
    import src.review as m_review
    import src.ensemble as m_ensemble
    import src.interpretability_vision as m_interp

    orig_review_fn = m_review.review
    orig_run_shift_fn = m_review.run_shift
    orig_restore_fn = m_review.restore

    def check_identities() -> list[str]:
        errs = []
        cur = {
            "Panel.forward": m_panel.Panel.forward,
            "Panel.predict": m_panel.Panel.predict,
            "Camera.forward": m_panel.Camera.forward,
            "Classifier.forward": m_models.Classifier.forward,
            "ImageTabularClassifier.forward": m_models.ImageTabularClassifier.forward,
            "late_fusion_predict_prob": m_panel.late_fusion_predict_prob,
        }
        for k, v in orig_identities.items():
            if cur[k] is not v:
                errs.append(f"monkey-patched {k}")
        if m_review.review is not orig_review_fn:
            errs.append("monkey-patched src.review.review")
        if m_review.run_shift is not orig_run_shift_fn:
            errs.append("monkey-patched src.review.run_shift")
        if m_review.restore is not orig_restore_fn:
            errs.append("monkey-patched src.review.restore")
        return errs

    identity_errors = check_identities()

    with open(in_path, "rb") as f:
        payload = pickle.load(f)

    mode = payload["mode"]
    panels = {}
    panel_snapshots = {}
    for key, state in payload["panel_states"].items():
        p = m_review.restore(state)
        panels[key] = p
        panel_snapshots[key] = _snapshot_state(p)

    result: dict = {
        "mode": mode,
        "identity_errors_pre": list(identity_errors),
        "identity_errors_post": [],
        "model_state_mutated": [],
        "input_mutated": [],
        "stream_order_violations": [],
        "fatal_error": None,
    }

    try:
        if mode == "main":
            # Part 1 boundary direct calls
            p1_out = []
            for item in payload["p1_cases"]:
                w, mut = _check_immutability(
                    m_ensemble.search_weights,
                    item["val_preds"].copy(),
                    item["labels"].copy(),
                )
                if mut:
                    result["input_mutated"].append(item["name"])
                p1_out.append({"name": item["name"], "weights": np.asarray(w)})
            result["p1_out"] = p1_out

            # Part 2 boundary direct calls
            p2_out = []
            for item in payload["p2_cases"]:
                panel = panels[item["panel_key"]]
                attr, mut = _check_immutability(
                    m_interp.explain,
                    panel,
                    item["weights"].copy(),
                    torch.from_numpy(item["image"].copy()),
                    torch.from_numpy(item["chart"].copy()),
                    item["regions"].copy(),
                    torch.from_numpy(item["image_base"].copy()),
                    torch.from_numpy(item["chart_base"].copy()),
                )
                if mut:
                    result["input_mutated"].append(item["name"])
                if not _state_equal(panel_snapshots[item["panel_key"]], _snapshot_state(panel)):
                    result["model_state_mutated"].append(item["name"])
                p2_out.append({"name": item["name"], "attr": np.asarray(attr)})
            result["p2_out"] = p2_out

            # Part 3 scored reviews (72 lesions) with native PyTorch hooks
            review_hooks = {k: 0 for k in ("fixed", "chart", "photo", "early", "joint")}
            p3_out = []
            for item in payload["p3_lesions"]:
                panel = panels[item["panel_key"]]
                handles = _attach_hooks(panel, review_hooks)
                try:
                    out = m_review.review(
                        panel,
                        item["val_preds"].copy(),
                        item["labels"].copy(),
                        torch.from_numpy(item["image"].copy()),
                        torch.from_numpy(item["chart"].copy()),
                        item["regions"].copy(),
                        item["mass"].copy(),
                        int(item["k"]),
                        torch.from_numpy(item["image_base"].copy()),
                        torch.from_numpy(item["chart_base"].copy()),
                        float(item["max_weight"]),
                    )
                finally:
                    _remove_hooks(handles)
                if not _state_equal(panel_snapshots[item["panel_key"]], _snapshot_state(panel)):
                    result["model_state_mutated"].append(item["id"])
                w, prob, attr, v = out
                p3_out.append({
                    "id": item["id"],
                    "weights": w,
                    "prob": prob,
                    "attr": attr,
                    "v": v,
                })
            result["p3_out"] = p3_out
            result["review_hooks"] = review_hooks

            # Part 3 boundary reduce_panel calls (2 calls)
            p3_b_out = []
            for item in payload["p3_boundary_inputs"]:
                v, mut = _check_immutability(
                    m_ensemble.reduce_panel,
                    item["prob"].copy(),
                    item["attr"].copy(),
                    item["mass"].copy(),
                    int(item["k"]),
                    float(item["max_weight"]),
                )
                if mut:
                    result["input_mutated"].append(item["name"])
                p3_b_out.append({"name": item["name"], "v": np.asarray(v)})
            result["p3_boundary_out"] = p3_b_out

            # Part 4 scored shifts (36 shifts) with native PyTorch hooks
            shift_hooks = {k: 0 for k in ("fixed", "chart", "photo", "early", "joint")}
            p4_out = []
            for item in payload["p4_shifts"]:
                panel = panels[item["panel_key"]]
                stream, st_state = _make_causal_stream(
                    item["images"], item["charts"], item["labels"],
                    item["num_days"], item["feedback_lag"],
                )
                handles = _attach_hooks(panel, shift_hooks)
                try:
                    acq, w_seq, p_seq, s_seq = m_review.run_shift(
                        panel,
                        item["val_preds"].copy(),
                        item["val_labels"].copy(),
                        stream,
                        int(item["num_days"]),
                        int(item["budget"]),
                        int(item["daily_cap"]),
                        float(item["alpha"]),
                        int(item["feedback_lag"]),
                    )
                finally:
                    _remove_hooks(handles)
                if st_state["order_violations"]:
                    result["stream_order_violations"].append({item["id"]: st_state["order_violations"]})
                if not _state_equal(panel_snapshots[item["panel_key"]], _snapshot_state(panel)):
                    result["model_state_mutated"].append(item["id"])
                p4_out.append({
                    "id": item["id"],
                    "acq": acq,
                    "w_seq": w_seq,
                    "p_seq": p_seq,
                    "s_seq": s_seq,
                })
            result["p4_out"] = p4_out
            result["shift_hooks"] = shift_hooks

            # Part 4 short shift checks (5 shifts)
            p4_short_out = []
            for item in payload["p4_short"]:
                panel = panels[item["panel_key"]]
                stream, st_state = _make_causal_stream(
                    item["images"], item["charts"], item["labels"],
                    item["num_days"], item["feedback_lag"],
                )
                acq, w_seq, p_seq, s_seq = m_review.run_shift(
                    panel,
                    item["val_preds"].copy(),
                    item["val_labels"].copy(),
                    stream,
                    int(item["num_days"]),
                    int(item["budget"]),
                    int(item["daily_cap"]),
                    float(item["alpha"]),
                    int(item["feedback_lag"]),
                )
                if st_state["order_violations"]:
                    result["stream_order_violations"].append({item["id"]: st_state["order_violations"]})
                p4_short_out.append({
                    "id": item["id"],
                    "acq": acq,
                    "w_seq": w_seq,
                    "p_seq": p_seq,
                    "s_seq": s_seq,
                })
            result["p4_short_out"] = p4_short_out

            # Determinism repeat calls (3 reviews + 1 shift)
            det_reviews = []
            for idx in payload["det_review_indices"]:
                item = payload["p3_lesions"][idx]
                panel = panels[item["panel_key"]]
                w, prob, attr, v = m_review.review(
                    panel,
                    item["val_preds"].copy(),
                    item["labels"].copy(),
                    torch.from_numpy(item["image"].copy()),
                    torch.from_numpy(item["chart"].copy()),
                    item["regions"].copy(),
                    item["mass"].copy(),
                    int(item["k"]),
                    torch.from_numpy(item["image_base"].copy()),
                    torch.from_numpy(item["chart_base"].copy()),
                    float(item["max_weight"]),
                )
                det_reviews.append({"idx": idx, "weights": w, "prob": prob, "attr": attr, "v": v})
            result["det_reviews"] = det_reviews

            det_shifts = []
            for idx in payload["det_shift_indices"]:
                item = payload["p4_shifts"][idx]
                panel = panels[item["panel_key"]]
                stream, _ = _make_causal_stream(
                    item["images"], item["charts"], item["labels"],
                    item["num_days"], item["feedback_lag"],
                )
                acq, w_seq, p_seq, s_seq = m_review.run_shift(
                    panel,
                    item["val_preds"].copy(),
                    item["val_labels"].copy(),
                    stream,
                    int(item["num_days"]),
                    int(item["budget"]),
                    int(item["daily_cap"]),
                    float(item["alpha"]),
                    int(item["feedback_lag"]),
                )
                det_shifts.append({"idx": idx, "acq": acq, "w_seq": w_seq, "p_seq": p_seq, "s_seq": s_seq})
            result["det_shifts"] = det_shifts

        elif mode == "prefix":
            # Independent worker pass for strict causality / prefix & session isolation checks
            prefix_out = []
            for item in payload["prefix_shifts"]:
                panel = panels[item["panel_key"]]
                stream, st_state = _make_causal_stream(
                    item["images"], item["charts"], item["labels"],
                    item["num_days"], item["feedback_lag"],
                )
                acq, w_seq, p_seq, s_seq = m_review.run_shift(
                    panel,
                    item["val_preds"].copy(),
                    item["val_labels"].copy(),
                    stream,
                    int(item["num_days"]),
                    int(item["budget"]),
                    int(item["daily_cap"]),
                    float(item["alpha"]),
                    int(item["feedback_lag"]),
                )
                if st_state["order_violations"]:
                    result["stream_order_violations"].append({item["name"]: st_state["order_violations"]})
                prefix_out.append({
                    "name": item["name"],
                    "cut_day": int(item["cut_day"]),
                    "source_shift_idx": int(item["source_shift_idx"]),
                    "acq": acq,
                    "w_seq": w_seq,
                    "p_seq": p_seq,
                    "s_seq": s_seq,
                })
            result["prefix_out"] = prefix_out

    except Exception:
        result["fatal_error"] = traceback.format_exc()

    result["identity_errors_post"] = check_identities()
    # ru_maxrss on Linux is in KiB
    result["peak_rss_mib"] = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0

    with open(out_path, "wb") as f:
        pickle.dump(result, f, protocol=pickle.HIGHEST_PROTOCOL)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(2)
    run_worker(sys.argv[1], sys.argv[2])
