"""Isolated candidate worker for hidden verification.
Runs in a fresh Python process with single-threaded numeric libraries and
receives only raw problem inputs via IPC JSON (zero ground truth).
"""
import argparse
import copy
import json
import math
import os
import resource
import sys
import time
import traceback

WORKSPACE = "/workspace"
if WORKSPACE not in sys.path:
    sys.path.insert(0, WORKSPACE)


def _is_seq(x):
    return type(x) in (list, tuple)


def _is_num(x):
    return type(x) in (int, float) and math.isfinite(x)


def _is_int(x):
    return type(x) is int


def validate_evaluate_output(theta, result, expected_ns):
    """Validate strict native Python types before JSON serialization."""
    errs = []
    if not _is_seq(theta) or len(theta) != 3:
        errs.append(f"theta must be list/tuple of length 3, got {type(theta).__name__}")
    else:
        for i, v in enumerate(theta):
            if not _is_num(v):
                errs.append(f"theta[{i}] must be finite native int/float, got {type(v).__name__}")
    if not _is_seq(result) or len(result) != len(expected_ns):
        errs.append(f"result length mismatch: got {len(result) if _is_seq(result) else type(result).__name__}, expected {len(expected_ns)}")
        return errs
    for p_idx, (entry, N) in enumerate(zip(result, expected_ns)):
        if not _is_seq(entry) or len(entry) != 2:
            errs.append(f"patient {p_idx}: malformed driver result entry")
            continue
        rows, metrics = entry
        if not _is_seq(rows):
            errs.append(f"patient {p_idx}: panel must be list/tuple, got {type(rows).__name__}")
            continue
        for r_idx, pair in enumerate(rows):
            if not _is_seq(pair) or len(pair) != 2:
                errs.append(f"patient {p_idx} row {r_idx}: pair must be length-2 list/tuple")
                break
            lbls, w = pair
            if not _is_seq(lbls) or len(lbls) != N:
                errs.append(f"patient {p_idx} row {r_idx}: labels must be length-{N} list/tuple")
                break
            if not all(_is_int(x) for x in lbls):
                bad = [type(x).__name__ for x in lbls if not _is_int(x)]
                errs.append(f"patient {p_idx} row {r_idx}: non-native-int labels {bad[:3]}")
                break
            if not _is_num(w):
                errs.append(f"patient {p_idx} row {r_idx}: weight must be finite native int/float, got {type(w).__name__}")
                break
        if len(errs) >= 10:
            break
    return errs


def run_main(inp_path, out_path):
    t_start = time.monotonic()
    with open(inp_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    report = {
        "ok": True,
        "error": None,
        "monkey_patch_ok": True,
        "monkey_patch_details": [],
        "non_mutation_ok": True,
        "non_mutation_details": [],
        "temporal_direct_checks": [],
        "recurrence_outputs": [],
        "interface_outputs": [],
        "interface_type_errors": [],
        "scored_outputs": [],
        "scored_type_errors": [],
        "elapsed_sec": 0.0,
        "self_maxrss_kb": 0,
        "child_maxrss_kb": 0,
    }

    try:
        import torch
        import vertex_labeling_util as vu

        # Snapshot original supplied functions in vertex_labeling_util BEFORE importing v_optimizer/pipeline
        vu_funcs = [
            "migration_number",
            "seeding_site_number",
            "comigration_number_approximation",
            "genetic_distance_score",
            "organotropism_score",
            "get_leaf_labels_from_U",
            "full_adj_matrix_from_internal_node_idx_to_sites_present",
            "full_adj_matrix_using_inferred_observed_clones",
            "path_matrix_dense",
            "pareto_front",
            "stable_softmax",
        ]
        vu_snap = {name: (getattr(vu, name), getattr(vu, name).__code__.co_code) for name in vu_funcs}

        import pipeline
        import v_optimizer

        pipe_funcs = ["expand", "evaluate", "recurrences"]
        pipe_snap = {name: (getattr(pipeline, name), getattr(pipeline, name).__code__.co_code) for name in pipe_funcs}

        def check_no_patch(stage):
            for name, (orig_fn, orig_code) in vu_snap.items():
                cur = getattr(vu, name, None)
                if cur is not orig_fn or getattr(cur, "__code__", None) is None or cur.__code__.co_code != orig_code:
                    report["monkey_patch_ok"] = False
                    report["monkey_patch_details"].append(f"{stage}: vertex_labeling_util.{name} modified")
            for name, (orig_fn, orig_code) in pipe_snap.items():
                cur = getattr(pipeline, name, None)
                if cur is not orig_fn or getattr(cur, "__code__", None) is None or cur.__code__.co_code != orig_code:
                    report["monkey_patch_ok"] = False
                    report["monkey_patch_details"].append(f"{stage}: pipeline.{name} modified")

        check_no_patch("post_import")

        # 1. Recurrence audits (both pipeline.recurrences and direct vu.temporal checks)
        for audit in payload["recurrence_audits"]:
            a = audit["patient"]
            labelings = audit["labelings"]
            a_copy = copy.deepcopy(a)
            lbl_copy = copy.deepcopy(labelings)
            rec_out = pipeline.recurrences(a_copy, lbl_copy)
            report["recurrence_outputs"].append({"name": audit["name"], "values": rec_out})

            # Direct temporal(A, V) type/shape/device/non-mutation check on singleton & non_mutation batches
            if audit["name"] in ("singleton_B1", "non_mutation_B48", "max_scale_D58_B96"):
                A, G, L = pipeline.expand(a)
                z = torch.tensor(labelings)
                V = torch.cat([
                    torch.nn.functional.one_hot(z, len(a["O"])).transpose(1, 2),
                    L.expand(len(z), -1, -1),
                ], dim=2).double()
                A_ref = A.clone()
                V_ref = V.clone()
                t_out = vu.temporal(A, V)
                chk = {
                    "name": audit["name"],
                    "is_tensor": isinstance(t_out, torch.Tensor),
                    "is_cpu": isinstance(t_out, torch.Tensor) and t_out.device.type == "cpu",
                    "shape_ok": isinstance(t_out, torch.Tensor) and tuple(t_out.shape) == (len(labelings),),
                    "dtype_ok": (
                        isinstance(t_out, torch.Tensor)
                        and not t_out.is_complex()
                        and t_out.dtype != torch.bool
                        and (t_out.is_floating_point() or t_out.dtype in (
                            torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8
                        ))
                    ),
                    "finite_ok": isinstance(t_out, torch.Tensor) and bool(torch.isfinite(t_out.double()).all().item()),
                    "A_unmutated": bool(torch.equal(A, A_ref)),
                    "V_unmutated": bool(torch.equal(V, V_ref)),
                }
                report["temporal_direct_checks"].append(chk)
                if not (chk["A_unmutated"] and chk["V_unmutated"]):
                    report["non_mutation_ok"] = False
                    report["non_mutation_details"].append(f"temporal mutated inputs on {audit['name']}")

        # 2. Interface cohorts (with explicit non-mutation check on v_optimizer.infer)
        for ic_idx, group in enumerate(payload["interface_cohorts"]):
            expected_ns = [len(a["parent"]) for a in group]
            # Direct non-mutation check on v_optimizer.infer
            trees = [pipeline.expand(a) for a in group]
            organs = [torch.tensor(a["O"], dtype=torch.float64) for a in group]
            trees_ref = [(A.clone(), G.clone(), L.clone()) for (A, G, L) in trees]
            organs_ref = [O.clone() for O in organs]
            n_trees_before = len(trees)
            n_organs_before = len(organs)
            _th_chk, _pn_chk = v_optimizer.infer(trees, organs)
            if len(trees) != n_trees_before or len(organs) != n_organs_before:
                report["non_mutation_ok"] = False
                report["non_mutation_details"].append(f"interface cohort {ic_idx}: mutated input list length")
            else:
                for p_i, ((A, G, L), (Ar, Gr, Lr), O, Or) in enumerate(zip(trees, trees_ref, organs, organs_ref)):
                    if not (torch.equal(A, Ar) and torch.equal(G, Gr) and torch.equal(L, Lr) and torch.equal(O, Or)):
                        report["non_mutation_ok"] = False
                        report["non_mutation_details"].append(f"interface cohort {ic_idx} patient {p_i}: mutated tensor")

            # Standard pipeline.evaluate call
            theta, res = pipeline.evaluate(copy.deepcopy(group))
            t_errs = validate_evaluate_output(theta, res, expected_ns)
            report["interface_type_errors"].append(t_errs)
            report["interface_outputs"].append([theta, res])

        # 3. 30 Scored cohorts via pipeline.evaluate
        for sc_idx, group in enumerate(payload["scored_cohorts"]):
            expected_ns = [len(a["parent"]) for a in group]
            theta, res = pipeline.evaluate(copy.deepcopy(group))
            t_errs = validate_evaluate_output(theta, res, expected_ns)
            if t_errs:
                report["scored_type_errors"].append({"cohort": sc_idx, "errors": t_errs})
            report["scored_outputs"].append([theta, res])

        check_no_patch("post_eval")

    except Exception as exc:
        report["ok"] = False
        report["error"] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"

    report["elapsed_sec"] = time.monotonic() - t_start
    report["self_maxrss_kb"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    report["child_maxrss_kb"] = int(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, separators=(",", ":"))


def run_repeat(inp_path, out_path):
    t_start = time.monotonic()
    with open(inp_path, "r", encoding="utf-8") as f:
        group = json.load(f)
    report = {
        "ok": True,
        "error": None,
        "output": None,
        "elapsed_sec": 0.0,
        "self_maxrss_kb": 0,
        "child_maxrss_kb": 0,
    }
    try:
        import pipeline
        theta, res = pipeline.evaluate(group)
        report["output"] = [theta, res]
    except Exception as exc:
        report["ok"] = False
        report["error"] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
    report["elapsed_sec"] = time.monotonic() - t_start
    report["self_maxrss_kb"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    report["child_maxrss_kb"] = int(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, separators=(",", ":"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["main", "repeat"], required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    if args.mode == "main":
        run_main(args.input, args.output)
    else:
        run_repeat(args.input, args.output)


if __name__ == "__main__":
    main()
