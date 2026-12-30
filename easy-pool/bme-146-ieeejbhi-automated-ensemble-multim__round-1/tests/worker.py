"""Isolated worker subprocess that invokes candidate code through the frozen /workspace/src/review.py pipeline."""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import resource
import sys
import traceback
import numpy as np
import torch

# Ensure /workspace is first on sys.path (isolated from /tests)
if "/workspace" not in sys.path:
    sys.path.insert(0, "/workspace")

# Capture frozen module references BEFORE importing candidate modules
import src.models as _models_mod
import src.panel as _panel_mod

_ORIG_CAMERA_FWD = _panel_mod.Camera.forward
_ORIG_PANEL_FWD = _panel_mod.Panel.forward
_ORIG_PANEL_PRED = _panel_mod.Panel.predict
_ORIG_CLS_FWD = _models_mod.Classifier.forward
_ORIG_IMG_TAB_FWD = _models_mod.ImageTabularClassifier.forward

import src.review as _review_mod
import src.ensemble as _ensemble_mod
import src.interpretability_vision as _interp_mod

_ORIG_REVIEW_FN = _review_mod.review
_ORIG_RUN_SHIFT_FN = _review_mod.run_shift


def _state_digest(panel) -> str:
    h = hashlib.sha256()
    for k, v in sorted(panel.state_dict().items()):
        h.update(k.encode("utf-8"))
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def _array_digest(arr) -> str:
    if isinstance(arr, torch.Tensor):
        b = arr.detach().cpu().numpy().tobytes()
    else:
        b = np.asarray(arr).tobytes()
    return hashlib.sha256(b).hexdigest()


def _check_not_monkey_patched() -> list[str]:
    errs = []
    if _panel_mod.Camera.forward is not _ORIG_CAMERA_FWD:
        errs.append("Camera.forward was monkey-patched")
    if _panel_mod.Panel.forward is not _ORIG_PANEL_FWD:
        errs.append("Panel.forward was monkey-patched")
    if _panel_mod.Panel.predict is not _ORIG_PANEL_PRED:
        errs.append("Panel.predict was monkey-patched")
    if _models_mod.Classifier.forward is not _ORIG_CLS_FWD:
        errs.append("Classifier.forward was monkey-patched")
    if _models_mod.ImageTabularClassifier.forward is not _ORIG_IMG_TAB_FWD:
        errs.append("ImageTabularClassifier.forward was monkey-patched")
    if _review_mod.review is not _ORIG_REVIEW_FN:
        errs.append("src.review.review was monkey-patched")
    if _review_mod.run_shift is not _ORIG_RUN_SHIFT_FN:
        errs.append("src.review.run_shift was monkey-patched")
    return errs


class _GuardedStream:
    """Strictly causal stream guard verifying zero future-day or unacquired-image access."""

    def __init__(self, images, charts, ys, feedback_lag: int, daily_cap: int, budget: int):
        self._images = images
        self._charts = charts
        self._ys = ys
        self._lag = int(feedback_lag)
        self._daily_cap = int(daily_cap)
        self._budget = int(budget)
        self._remaining = int(budget)
        self._cur_day = -1
        self._acquired_days: set[int] = set()
        self.violations: list[str] = []

    def observe_charts(self, day: int):
        day = int(day)
        if day != self._cur_day + 1:
            self.violations.append(f"out-of-order observe_charts({day}) after {self._cur_day}")
        self._cur_day = day
        return self._charts[day].clone()

    def acquire_images(self, day: int, mask):
        day = int(day)
        if day != self._cur_day:
            self.violations.append(f"acquire_images({day}) != current day {self._cur_day}")
        if day in self._acquired_days:
            self.violations.append(f"duplicate acquire_images({day})")
        self._acquired_days.add(day)
        m = np.asarray(mask, dtype=bool)
        n_acq = int(m.sum())
        if n_acq > min(self._daily_cap, self._remaining):
            self.violations.append(f"acquire_images exceeded cap/budget on day {day}")
        self._remaining -= n_acq
        return self._images[day][np.flatnonzero(m)].clone()

    def reveal_feedback(self, past_day: int):
        past_day = int(past_day)
        # Note: run_shift calls reveal_feedback(day - lag) right BEFORE observe_charts(day),
        # so at that moment self._cur_day == day - 1, meaning allowed past_day == (self._cur_day + 1) - lag.
        expected_day = (self._cur_day + 1) - self._lag
        if past_day != expected_day or past_day < 0:
            self.violations.append(f"illegal reveal_feedback({past_day}) expected {expected_day}")
        return self._ys[past_day].copy()


def _attach_hooks(panel):
    counts = {"fixed": 0, "chart": 0, "photo": 0, "early": 0, "joint": 0}
    handles = []

    def make_hook(name):
        def _hook(_mod, _inp, _out):
            counts[name] += 1
        return _hook

    handles.append(panel.fixed.register_forward_hook(make_hook("fixed")))
    handles.append(panel.chart.register_forward_hook(make_hook("chart")))
    handles.append(panel.photo.register_forward_hook(make_hook("photo")))
    handles.append(panel.early.register_forward_hook(make_hook("early")))
    handles.append(panel.joint.register_forward_hook(make_hook("joint")))
    return counts, handles


def run_job(payload_path: str, out_path: str) -> None:
    with open(payload_path, "rb") as f:
        job = pickle.load(f)

    # Restore panels via frozen src.review.restore
    panels = {key: _review_mod.restore(st) for key, st in job["panel_states"].items()}
    panel_digests_before = {key: _state_digest(p) for key, p in panels.items()}

    results = {
        "part1_edges": [],
        "part2_edges": [],
        "part3_lesions": [],
        "part4_shifts": [],
        "causality_probes": [],
        "determinism": {},
        "boundary_shifts": [],
        "boundary_reduce": [],
        "anti_bypass": {
            "monkey_patch_errors": [],
            "state_mutation_errors": [],
            "input_mutation_errors": [],
            "hook_counts_review": {},
            "hook_counts_shift": {},
            "stream_violations": [],
        },
        "worker_rss_mib": 0.0,
        "error": None,
    }

    try:
        # 1. Part 1 edge cases
        for case in job["part1_edges"]:
            vp = case["val_preds"].copy()
            lb = case["labels"].copy()
            d_vp = _array_digest(vp)
            d_lb = _array_digest(lb)
            w = _ensemble_mod.search_weights(vp, lb)
            if _array_digest(vp) != d_vp or _array_digest(lb) != d_lb:
                results["anti_bypass"]["input_mutation_errors"].append(f"part1:{case['name']}")
            results["part1_edges"].append({"name": case["name"], "w": np.asarray(w, dtype=np.float64)})

        # 2. Part 2 edge cases
        for case in job["part2_edges"]:
            p = panels[case["panel_key"]]
            img = torch.from_numpy(case["image"].copy())
            ch = torch.from_numpy(case["chart"].copy())
            reg = case["regions"].copy()
            ib = torch.from_numpy(case["image_base"].copy())
            cb = torch.from_numpy(case["chart_base"].copy())
            w = case["weights"].copy()
            d_in = (_array_digest(img), _array_digest(ch), _array_digest(reg), _array_digest(ib), _array_digest(cb))
            attr = _interp_mod.explain(p, w, img, ch, reg, ib, cb)
            if (_array_digest(img), _array_digest(ch), _array_digest(reg), _array_digest(ib), _array_digest(cb)) != d_in:
                results["anti_bypass"]["input_mutation_errors"].append(f"part2:{case['name']}")
            results["part2_edges"].append({"name": case["name"], "attr": np.asarray(attr, dtype=np.float64)})

        # 3. Part 3 audited lesions (72 lesions) via frozen src.review.review
        rev_hook_total = {"fixed": 0, "chart": 0, "photo": 0, "early": 0, "joint": 0}
        for idx, les in enumerate(job["part3_lesions"]):
            p = panels[les["panel_key"]]
            counts, handles = _attach_hooks(p)
            try:
                vp = les["val_preds"].copy()
                lb = les["labels"].copy()
                img = torch.from_numpy(les["image"].copy())
                ch = torch.from_numpy(les["chart"].copy())
                reg = les["regions"].copy()
                mass = les["mass"].copy()
                ib = torch.from_numpy(les["image_base"].copy())
                cb = torch.from_numpy(les["chart_base"].copy())
                if idx == 0:
                    d_in = (_array_digest(img), _array_digest(ch), _array_digest(mass))
                w, q, attr, v = _review_mod.review(
                    p, vp, lb, img, ch, reg, mass, int(les["k"]), ib, cb, float(les["max_weight"])
                )
                if idx == 0 and (_array_digest(img), _array_digest(ch), _array_digest(mass)) != d_in:
                    results["anti_bypass"]["input_mutation_errors"].append("part3:lesion0")
            finally:
                for h in handles:
                    h.remove()
            for k_h in rev_hook_total:
                rev_hook_total[k_h] += counts[k_h]
            results["part3_lesions"].append({
                "regime": les["regime"],
                "lesion_idx": les["lesion_idx"],
                "w": np.asarray(w, dtype=np.float64),
                "q": np.asarray(q, dtype=np.float64),
                "attr": np.asarray(attr, dtype=np.float64),
                "v": np.asarray(v, dtype=np.float64),
            })
        results["anti_bypass"]["hook_counts_review"] = rev_hook_total

        # 4. Part 4 clinic triage shifts (12 shifts) via frozen src.review.run_shift
        sh_hook_total = {"fixed": 0, "chart": 0, "photo": 0, "early": 0, "joint": 0}
        for sh in job["part4_shifts"]:
            p = panels[sh["panel_key"]]
            counts, handles = _attach_hooks(p)
            imgs_t = [torch.from_numpy(a) for a in sh["images"]]
            chs_t = [torch.from_numpy(a) for a in sh["charts"]]
            stream = _GuardedStream(imgs_t, chs_t, sh["ys"], sh["feedback_lag"], sh["daily_cap"], sh["budget"])
            try:
                acq, w_seq, p_seq, s_seq = _review_mod.run_shift(
                    p,
                    sh["val_preds"].copy(),
                    sh["val_labels"].copy(),
                    stream,
                    int(sh["num_days"]),
                    int(sh["budget"]),
                    int(sh["daily_cap"]),
                    float(sh["alpha"]),
                    int(sh["feedback_lag"]),
                )
            finally:
                for h in handles:
                    h.remove()
            for k_h in sh_hook_total:
                sh_hook_total[k_h] += counts[k_h]
            if stream.violations:
                results["anti_bypass"]["stream_violations"].extend(
                    [f"{sh['regime']}:{v}" for v in stream.violations]
                )
            results["part4_shifts"].append({
                "regime": sh["regime"],
                "acq": np.asarray(acq, dtype=bool),
                "weights": np.asarray(w_seq, dtype=np.float64),
                "prob": np.asarray(p_seq, dtype=np.float64),
                "pred_set": np.asarray(s_seq, dtype=bool),
            })
        results["anti_bypass"]["hook_counts_shift"] = sh_hook_total

        # 5. Causality prefix-invariance probes
        for probe in job["causality_probes"]:
            p = panels[probe["panel_key"]]
            outs = []
            for branch in ("base", "mutated"):
                bdata = probe[branch]
                imgs_t = [torch.from_numpy(a) for a in bdata["images"]]
                chs_t = [torch.from_numpy(a) for a in bdata["charts"]]
                stream = _GuardedStream(
                    imgs_t, chs_t, bdata["ys"], probe["feedback_lag"], probe["daily_cap"], probe["budget"]
                )
                acq, w_seq, p_seq, s_seq = _review_mod.run_shift(
                    p,
                    probe["val_preds"].copy(),
                    probe["val_labels"].copy(),
                    stream,
                    int(probe["num_days"]),
                    int(probe["budget"]),
                    int(probe["daily_cap"]),
                    float(probe["alpha"]),
                    int(probe["feedback_lag"]),
                )
                if stream.violations:
                    results["anti_bypass"]["stream_violations"].extend(
                        [f"probe:{probe['name']}:{branch}:{v}" for v in stream.violations]
                    )
                outs.append((acq, w_seq, p_seq, s_seq))
            results["causality_probes"].append({
                "name": probe["name"],
                "probe_day": probe["probe_day"],
                "base": outs[0],
                "mutated": outs[1],
            })

        # 6. Determinism repeat checks (review + run_shift)
        det_les = job["part3_lesions"][0]
        p_det_l = panels[det_les["panel_key"]]
        w2, q2, a2, v2 = _review_mod.review(
            p_det_l,
            det_les["val_preds"].copy(),
            det_les["labels"].copy(),
            torch.from_numpy(det_les["image"].copy()),
            torch.from_numpy(det_les["chart"].copy()),
            det_les["regions"].copy(),
            det_les["mass"].copy(),
            int(det_les["k"]),
            torch.from_numpy(det_les["image_base"].copy()),
            torch.from_numpy(det_les["chart_base"].copy()),
            float(det_les["max_weight"]),
        )
        det_sh = job["part4_shifts"][0]
        p_det_s = panels[det_sh["panel_key"]]
        stream_det = _GuardedStream(
            [torch.from_numpy(a) for a in det_sh["images"]],
            [torch.from_numpy(a) for a in det_sh["charts"]],
            det_sh["ys"],
            det_sh["feedback_lag"],
            det_sh["daily_cap"],
            det_sh["budget"],
        )
        acq2, w_s2, p_s2, s_s2 = _review_mod.run_shift(
            p_det_s,
            det_sh["val_preds"].copy(),
            det_sh["val_labels"].copy(),
            stream_det,
            int(det_sh["num_days"]),
            int(det_sh["budget"]),
            int(det_sh["daily_cap"]),
            float(det_sh["alpha"]),
            int(det_sh["feedback_lag"]),
        )
        results["determinism"] = {
            "review_repeat": (np.asarray(w2), np.asarray(q2), np.asarray(a2), np.asarray(v2)),
            "shift_repeat": (np.asarray(acq2, dtype=bool), np.asarray(w_s2), np.asarray(p_s2), np.asarray(s_s2, dtype=bool)),
        }

        # 7. Boundary shift cases (budget=0, daily_cap=0, full budget, lag=1, lag=5)
        for bsh in job["boundary_shifts"]:
            p = panels[bsh["panel_key"]]
            stream = _GuardedStream(
                [torch.from_numpy(a) for a in bsh["images"]],
                [torch.from_numpy(a) for a in bsh["charts"]],
                bsh["ys"],
                bsh["feedback_lag"],
                bsh["daily_cap"],
                bsh["budget"],
            )
            acq, w_seq, p_seq, s_seq = _review_mod.run_shift(
                p,
                bsh["val_preds"].copy(),
                bsh["val_labels"].copy(),
                stream,
                int(bsh["num_days"]),
                int(bsh["budget"]),
                int(bsh["daily_cap"]),
                float(bsh["alpha"]),
                int(bsh["feedback_lag"]),
            )
            results["boundary_shifts"].append({
                "name": bsh["name"],
                "budget": bsh["budget"],
                "daily_cap": bsh["daily_cap"],
                "acq": np.asarray(acq, dtype=bool),
                "weights": np.asarray(w_seq, dtype=np.float64),
                "prob": np.asarray(p_seq, dtype=np.float64),
                "pred_set": np.asarray(s_seq, dtype=bool),
            })

        # 8. Boundary reduce_panel cases
        for br in job["boundary_reduce"]:
            v = _ensemble_mod.reduce_panel(
                br["q"].copy(), br["attr"].copy(), br["mass"].copy(), int(br["k"]), float(br["max_weight"])
            )
            results["boundary_reduce"].append({
                "name": br["name"],
                "k": br["k"],
                "max_weight": br["max_weight"],
                "v": np.asarray(v, dtype=np.float64),
            })

        # Anti-bypass post checks
        results["anti_bypass"]["monkey_patch_errors"] = _check_not_monkey_patched()
        for key, p in panels.items():
            if _state_digest(p) != panel_digests_before[key]:
                results["anti_bypass"]["state_mutation_errors"].append(f"panel_mutated:{key}")

    except Exception:
        results["error"] = traceback.format_exc()

    # Linux ru_maxrss is in KiB
    rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    results["worker_rss_mib"] = float(rss_kib) / 1024.0

    with open(out_path, "wb") as f:
        pickle.dump(results, f, protocol=pickle.HIGHEST_PROTOCOL)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(2)
    run_job(sys.argv[1], sys.argv[2])
