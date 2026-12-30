"""
Isolated candidate execution worker for BME-Bench verifier.
Runs inside /workspace with single-threaded numeric libraries and returns raw
Python outputs via pickle so the verifier can audit exact native types,
immutability, upstream call paths, peak memory, and JSON size.
"""
import argparse
import gzip
import json
import os
import pickle
import resource
import sys
import time
import traceback

import torch

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["main", "repeat"], required=True)
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--repeat-cohort-idx", type=int, default=0)
    args = parser.parse_args()

    os.chdir("/workspace")
    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")

    try:
        torch.set_num_threads(1)
    except Exception:
        pass

    t0 = time.monotonic()
    payload = {
        "ok": False,
        "error": None,
        "traceback": None,
        "elapsed_sec": 0.0,
        "ru_maxrss_self_kib": 0,
        "ru_maxrss_children_kib": 0,
    }

    try:
        with gzip.open(args.inputs, "rb") as f:
            data = json.loads(f.read().decode("utf-8"))

        import vertex_labeling_util as vu
        import v_optimizer
        import pipeline

        if args.mode == "repeat":
            cohort = data["scored"][args.repeat_cohort_idx]["patients"]
            res = pipeline.evaluate(cohort)
            payload["ok"] = True
            payload["repeat_result"] = res
        else:
            # Install non-intrusive call-counting wrappers to verify real upstream execution
            # and detect runtime monkeypatching of pipeline / vertex_labeling_util.
            call_counts = {}
            wrappers = {}

            def make_wrapper(mod, attr):
                orig = getattr(mod, attr)
                call_counts[attr] = 0
                def wrapped(*a, **kw):
                    call_counts[attr] += 1
                    return orig(*a, **kw)
                setattr(mod, attr, wrapped)
                wrappers[(mod, attr)] = wrapped

            vu_attrs = [
                "temporal",
                "migration_number",
                "comigration_number_approximation",
                "seeding_site_number",
                "genetic_distance_score",
                "organotropism_score",
                "full_adj_matrix_using_inferred_observed_clones",
            ]
            for attr in vu_attrs:
                make_wrapper(vu, attr)
            make_wrapper(v_optimizer, "infer")
            orig_eval = pipeline.evaluate
            orig_rec = pipeline.recurrences
            orig_exp = pipeline.expand

            # 1. Direct recurrence audits (type, device, shape, immutability, and pipeline.recurrences)
            rec_results = []
            for case in data["recurrence_audits"]:
                a = case["patient"]
                labs = case["labelings"]
                A, G, L = pipeline.expand(a)
                z = torch.tensor(labs, dtype=torch.long)
                V = torch.cat([
                    torch.nn.functional.one_hot(z, len(a["O"])).transpose(1, 2),
                    L.expand(len(z), -1, -1),
                ], dim=2).double()
                A_orig = A.clone()
                V_orig = V.clone()
                out = vu.temporal(A, V)
                is_tensor = isinstance(out, torch.Tensor)
                is_cpu = is_tensor and (out.device.type == "cpu")
                is_real_num = is_tensor and (not out.is_complex()) and (out.dtype != torch.bool) and (
                    out.is_floating_point() or out.dtype in (
                        torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8
                    )
                )
                shape_ok = is_tensor and (tuple(out.shape) == (len(labs),))
                finite_ok = is_tensor and is_real_num and bool(torch.isfinite(out.double()).all().item())
                immut_ok = bool(torch.equal(A, A_orig) and torch.equal(V, V_orig))
                direct_vals = out.double().tolist() if (is_tensor and is_real_num and shape_ok) else None
                pipe_vals = pipeline.recurrences(a, labs)
                rec_results.append({
                    "name": case["name"],
                    "is_tensor": is_tensor,
                    "is_cpu": is_cpu,
                    "is_real_num": is_real_num,
                    "shape_ok": shape_ok,
                    "finite_ok": finite_ok,
                    "immut_ok": immut_ok,
                    "direct_vals": direct_vals,
                    "pipe_vals": pipe_vals,
                })

            # 2. Direct v_optimizer.infer immutability check on interface cohort 0
            g0 = data["interface"][0]["patients"]
            trees0 = [pipeline.expand(a) for a in g0]
            organs0 = [torch.tensor(a["O"], dtype=torch.float64) for a in g0]
            trees0_orig = [(A.clone(), G.clone(), L.clone()) for (A, G, L) in trees0]
            organs0_orig = [O.clone() for O in organs0]
            _ = v_optimizer.infer(trees0, organs0)
            infer_immut_ok = (len(trees0) == len(trees0_orig)) and (len(organs0) == len(organs0_orig))
            if infer_immut_ok:
                for (A, G, L), (A0, G0, L0) in zip(trees0, trees0_orig):
                    if not (torch.equal(A, A0) and torch.equal(G, G0) and torch.equal(L, L0)):
                        infer_immut_ok = False
                for O, O0 in zip(organs0, organs0_orig):
                    if not torch.equal(O, O0):
                        infer_immut_ok = False

            # 3. Evaluate 2 interface cohorts via pipeline.evaluate
            interface_results = []
            for item in data["interface"]:
                interface_results.append(pipeline.evaluate(item["patients"]))

            # 4. Evaluate 30 scored cohorts via pipeline.evaluate
            scored_results = []
            for item in data["scored"]:
                scored_results.append(pipeline.evaluate(item["patients"]))

            # 5. Verify no monkeypatching occurred during execution
            monkeypatch_clean = (
                pipeline.evaluate is orig_eval
                and pipeline.recurrences is orig_rec
                and pipeline.expand is orig_exp
                and all(getattr(mod, attr) is w for (mod, attr), w in wrappers.items())
            )

            payload["ok"] = True
            payload["rec_results"] = rec_results
            payload["infer_immut_ok"] = infer_immut_ok
            payload["interface_results"] = interface_results
            payload["scored_results"] = scored_results
            payload["call_counts"] = call_counts
            payload["monkeypatch_clean"] = monkeypatch_clean

    except Exception as exc:
        payload["error"] = f"{type(exc).__name__}: {exc}"
        payload["traceback"] = traceback.format_exc()

    payload["elapsed_sec"] = time.monotonic() - t0
    payload["ru_maxrss_self_kib"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    payload["ru_maxrss_children_kib"] = int(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)

    with open(args.out, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

if __name__ == "__main__":
    main()
