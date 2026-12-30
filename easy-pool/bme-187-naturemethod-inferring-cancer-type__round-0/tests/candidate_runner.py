"""Isolated candidate execution harness run in a fresh Python process."""
import json
import os
import resource
import sys
import time
import traceback

# Ensure /workspace is first on sys.path and load candidate modules cleanly
sys.path.insert(0, "/workspace")

import torch
import pipeline
import v_optimizer
import vertex_labeling_util as vu


def get_vmhwm_kb():
    try:
        with open("/proc/self/status", "r") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1])
    except Exception:
        pass
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def check_native_types(theta, panels, expected_ns):
    errors = []
    if not isinstance(theta, (list, tuple)) or len(theta) != 3:
        errors.append(f"theta must be length-3 list/tuple, got {type(theta).__name__}")
    else:
        for i, v in enumerate(theta):
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                errors.append(f"theta[{i}] must be native Python float/int, got {type(v).__name__}")
    if not isinstance(panels, (list, tuple)) or len(panels) != len(expected_ns):
        errors.append(f"panels length mismatch: expected {len(expected_ns)}, got {type(panels).__name__}")
        return errors
    for p_idx, (panel, N) in enumerate(zip(panels, expected_ns)):
        if not isinstance(panel, (list, tuple)) or not (1 <= len(panel) <= 6):
            errors.append(f"patient {p_idx}: panel must be list/tuple of length 1..6")
            continue
        for h_idx, item in enumerate(panel):
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                errors.append(f"patient {p_idx} row {h_idx}: must be (labels, weight) pair")
                continue
            labels, weight = item
            if not isinstance(labels, (list, tuple)) or len(labels) != N:
                errors.append(f"patient {p_idx} row {h_idx}: labels length != {N}")
            else:
                for c_idx, lv in enumerate(labels):
                    if isinstance(lv, bool) or not isinstance(lv, int):
                        errors.append(f"patient {p_idx} row {h_idx} clone {c_idx}: label must be native Python int, got {type(lv).__name__}")
                        break
            if isinstance(weight, bool) or not isinstance(weight, (int, float)):
                errors.append(f"patient {p_idx} row {h_idx}: weight must be native Python float/int, got {type(weight).__name__}")
    return errors


def run_all(payload_path, out_path, mode="full"):
    t0 = time.perf_counter()
    with open(payload_path, "r") as f:
        payload = json.load(f)

    out = {
        "ok": True,
        "error": None,
        "binding_ok": (pipeline.v_optimizer is v_optimizer) and (pipeline.vu is vu),
        "recurrence_results": [],
        "boundary_results": [],
        "cohort_results": [],
        "immutability_errors": [],
        "type_errors": [],
        "compact_json_bytes": 0,
        "elapsed_sec": 0.0,
        "peak_rss_self_kb": 0,
        "peak_rss_children_kb": 0,
    }

    if mode == "determinism":
        # Re-run the boundary cohort in a fresh process for determinism verification
        name, cohort = payload["determinism_cohort"]
        theta, res = pipeline.evaluate(cohort)
        out["determinism_result"] = {"name": name, "theta": list(theta), "patients": res}
        out["elapsed_sec"] = time.perf_counter() - t0
        with open(out_path, "w") as f:
            json.dump(out, f)
        return

    # 1. Direct temporal(A, V) audits + pipeline.recurrences + input immutability
    for name, a, labelings in payload["recurrence_audits"]:
        A, G, L = pipeline.expand(a)
        z = torch.tensor(labelings, dtype=torch.long)
        V = torch.cat([
            torch.nn.functional.one_hot(z, len(a["O"])).transpose(1, 2),
            L.expand(len(z), -1, -1)
        ], dim=2).double()
        A_snap = A.clone()
        V_snap = V.clone()
        t_res = vu.temporal(A, V)

        rec_check = {
            "name": name,
            "is_tensor": isinstance(t_res, torch.Tensor),
            "is_cpu": isinstance(t_res, torch.Tensor) and t_res.device.type == "cpu",
            "is_real_numeric": (
                isinstance(t_res, torch.Tensor)
                and not t_res.is_complex()
                and t_res.dtype != torch.bool
                and (t_res.is_floating_point() or t_res.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8))
            ),
            "shape_ok": isinstance(t_res, torch.Tensor) and tuple(t_res.shape) == (len(labelings),),
            "unmutated": bool(torch.equal(A, A_snap) and torch.equal(V, V_snap)),
            "values": t_res.detach().cpu().tolist() if isinstance(t_res, torch.Tensor) else None,
            "pipeline_values": pipeline.recurrences(a, labelings),
        }
        if not rec_check["unmutated"]:
            out["immutability_errors"].append(f"temporal mutated inputs on {name}")
        out["recurrence_results"].append(rec_check)

    # 2. Boundary cohorts (direct infer input immutability + native type check + pipeline.evaluate)
    for name, cohort in payload["boundary_cohorts"]:
        trees = [pipeline.expand(a) for a in cohort]
        organs = [torch.tensor(a["O"], dtype=torch.float64) for a in cohort]
        snaps = [((A.clone(), G.clone(), L.clone()), O.clone()) for (A, G, L), O in zip(trees, organs)]
        th_dir, panels_dir = v_optimizer.infer(trees, organs)
        for p_idx, (((A, G, L), O), ((As, Gs, Ls), Os)) in enumerate(zip(zip(trees, organs), snaps)):
            if not (torch.equal(A, As) and torch.equal(G, Gs) and torch.equal(L, Ls) and torch.equal(O, Os)):
                out["immutability_errors"].append(f"infer mutated inputs on {name} patient {p_idx}")
        t_errs = check_native_types(th_dir, panels_dir, [len(a["parent"]) for a in cohort])
        if t_errs:
            out["type_errors"].extend([f"{name}: {e}" for e in t_errs[:5]])

        theta, res = pipeline.evaluate(cohort)
        out["boundary_results"].append({
            "name": name,
            "theta": list(theta),
            "patients": res,
        })

    # 3. 12 scored cohorts via pipeline.evaluate (and verify native types on Cohort 0 & 11 via raw panels)
    scored_compact_payload = []
    for c_idx, cohort in enumerate(payload["scored_cohorts"]):
        theta, res = pipeline.evaluate(cohort)
        # Check native Python types of theta and rows
        raw_panels = [rows for rows, _metrics in res]
        t_errs = check_native_types(theta, raw_panels, [len(a["parent"]) for a in cohort])
        if t_errs:
            out["type_errors"].extend([f"cohort_{c_idx}: {e}" for e in t_errs[:5]])
        entry = {"cohort": c_idx, "theta": list(theta), "patients": res}
        out["cohort_results"].append(entry)
        scored_compact_payload.append([list(theta), res])

    compact_bytes = len(json.dumps(scored_compact_payload, separators=(",", ":")).encode("utf-8"))
    out["compact_json_bytes"] = compact_bytes
    out["elapsed_sec"] = time.perf_counter() - t0
    out["peak_rss_self_kb"] = max(get_vmhwm_kb(), int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    out["peak_rss_children_kb"] = int(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)

    with open(out_path, "w") as f:
        json.dump(out, f)


if __name__ == "__main__":
    mode = sys.argv[1]
    payload_path = sys.argv[2]
    out_path = sys.argv[3]
    try:
        run_all(payload_path, out_path, mode=mode)
    except Exception as exc:
        err_out = {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
        with open(out_path, "w") as f:
            json.dump(err_out, f)
        sys.exit(0)
