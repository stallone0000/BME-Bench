"""Independent Role B blind hidden verifier for matched oncology panel evaluation."""
import copy
import hashlib
import json
import os
import resource
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from reference import (
    BLOCK_NAMES,
    POOLED_LIMITS,
    SAFETY_LIMITS,
    check_audit_close,
    compute_safety_scores,
    compute_scales,
    evaluate_allocation,
    reference_audit,
)
from populations import (
    COHORTS_PER_POP,
    GRADED_P,
    NUM_POPULATIONS,
    POPULATION_SPECS,
    generate_edge_case_cohorts,
    generate_population_cohort,
)

WORKSPACE = Path("/workspace")
RESULTS_PATH = Path("/logs/verifier/results.json")
REWARD_PATH = Path("/logs/verifier/reward.txt")

EXPECTED_PREFIX_MARKER = b"    # PANEL EXTENSION\n"
EXPECTED_PREFIX_LEN = 9509
EXPECTED_PREFIX_SHA256 = "1527c20f775e5b7abb81d2be37299529ed8f2512ca5c307f54038a0ef53a024f"
EXPECTED_TORCH_UTILS_SHA256 = "8058219042d88db1822249cd45b785b04e8cb4471995414e4d2937ae172bad43"
MAX_RSS_BYTES = 3 * 1024 * 1024 * 1024  # 3 GiB


class VerifierRecorder:
    def __init__(self):
        self.cases = []
        self.families = {}

    def record(self, family, name, passed, detail="", metrics=None):
        passed = bool(passed)
        entry = {
            "family": family,
            "name": name,
            "passed": passed,
            "detail": str(detail),
        }
        if metrics is not None:
            entry["metrics"] = metrics
        self.cases.append(entry)
        fam = self.families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1
        return passed


def attach_execution_hooks(model):
    """Attach forward hooks to every encoder, fc_mu, decoder, attention, and head."""
    counts = {}
    handles = []

    def make_hook(key):
        counts[key] = 0

        def _hook(_mod, _inp, _out):
            counts[key] += 1

        return _hook

    for i in range(4):
        handles.append(model.encoders[i].register_forward_hook(make_hook(f"encoder_{i}")))
        handles.append(model.fc_mus[i].register_forward_hook(make_hook(f"fc_mu_{i}")))
        handles.append(model.decoders[i].register_forward_hook(make_hook(f"decoder_{i}")))
    handles.append(model.attention.register_forward_hook(make_hook("attention")))
    handles.append(model.head.register_forward_hook(make_hook("head")))
    return counts, handles


def remove_hooks(handles):
    for h in handles:
        h.remove()


def verify_hooks_fired(counts):
    missing = [k for k, v in counts.items() if v < 1]
    return len(missing) == 0, missing


def clone_inputs(x, mask, months, death, dcr, pairs):
    return (
        [t.clone() for t in x],
        mask.clone(),
        months.clone(),
        death.clone(),
        dcr.clone(),
        pairs.clone(),
    )


def inputs_unchanged(orig, curr):
    x0, m0, t0, d0, y0, p0 = orig
    x1, m1, t1, d1, y1, p1 = curr
    for a, b in zip(x0, x1):
        if not torch.equal(a, b):
            return False, "input x modified"
    for name, a, b in [("mask", m0, m1), ("months", t0, t1), ("death", d0, d1), ("dcr", y0, y1), ("pairs", p0, p1)]:
        if not torch.equal(a, b):
            return False, f"input {name} modified"
    return True, "ok"


def state_dict_unchanged(sd0, sd1):
    if set(sd0.keys()) != set(sd1.keys()):
        return False, "state_dict keys changed"
    for k in sd0:
        if not torch.equal(sd0[k], sd1[k]):
            return False, f"state_dict[{k}] modified"
    return True, "ok"


def check_contract_files(rec):
    att_path = WORKSPACE / "att_mil.py"
    tu_path = WORKSPACE / "MIL" / "model" / "torch_utils.py"

    # 1. att_mil.py prefix byte-exact preservation
    if not att_path.is_file():
        rec.record("contract_integrity", "att_mil_prefix_preserved", False, "att_mil.py missing")
        return False
    raw = att_path.read_bytes()
    idx = raw.find(EXPECTED_PREFIX_MARKER)
    if idx < 0:
        rec.record("contract_integrity", "att_mil_prefix_preserved", False, "literal '# PANEL EXTENSION' line missing")
        return False
    prefix = raw[: idx + len(EXPECTED_PREFIX_MARKER)]
    sha = hashlib.sha256(prefix).hexdigest()
    ok_prefix = (len(prefix) == EXPECTED_PREFIX_LEN) and (sha == EXPECTED_PREFIX_SHA256)
    rec.record(
        "contract_integrity",
        "att_mil_prefix_preserved",
        ok_prefix,
        f"len={len(prefix)} sha256={sha}",
    )

    # 2. torch_utils.py byte-exact preservation
    if not tu_path.is_file():
        rec.record("contract_integrity", "torch_utils_preserved", False, "MIL/model/torch_utils.py missing")
        return False
    tu_sha = hashlib.sha256(tu_path.read_bytes()).hexdigest()
    ok_tu = tu_sha == EXPECTED_TORCH_UTILS_SHA256
    rec.record("contract_integrity", "torch_utils_preserved", ok_tu, f"sha256={tu_sha}")

    return ok_prefix and ok_tu


def run_anti_bypass_and_invariants(rec, model_cls):
    edge_cases = generate_edge_case_cohorts(model_cls)

    # Probe 1: Weight-perturbation sensitivity across every model component
    probe_model, x, mask, months, death, dcr, pairs = edge_cases[0][1]
    base_sd = {k: v.clone() for k, v in probe_model.state_dict().items()}
    base_ref = reference_audit(probe_model, x, mask, months, death, dcr)

    with torch.inference_mode():
        counts, handles = attach_execution_hooks(probe_model)
        base_cand = probe_model.audit(x, mask, months, death, dcr)
        remove_hooks(handles)

    hooks_ok, missing = verify_hooks_fired(counts)
    rec.record(
        "anti_bypass_and_hooks",
        "all_module_hooks_executed",
        hooks_ok,
        "all 14 modules executed" if hooks_ok else f"missing hooks: {missing}",
    )
    ok_base, msg_base, err_base = check_audit_close(base_cand, base_ref)
    rec.record("anti_bypass_and_hooks", "probe_base_audit_exact", ok_base, f"{msg_base} (max_abs={err_base:.3e})")

    # Perturb each component independently and verify candidate tracks exact perturbed reference
    targets = [
        ("encoder_0", probe_model.encoders[0][0].weight),
        ("encoder_1", probe_model.encoders[1][0].weight),
        ("encoder_2", probe_model.encoders[2][0].weight),
        ("encoder_3", probe_model.encoders[3][0].weight),
        ("decoder_0", probe_model.decoders[0][-1].weight),
        ("decoder_1", probe_model.decoders[1][-1].weight),
        ("decoder_2", probe_model.decoders[2][-1].weight),
        ("decoder_3", probe_model.decoders[3][-1].weight),
        ("attention", probe_model.attention[0].weight),
        ("head", probe_model.head[-1].weight),
    ]
    all_sens_ok = True
    sens_failures = []
    for tname, param in targets:
        probe_model.load_state_dict(base_sd)
        with torch.no_grad():
            param.add_(0.25)
        ref_p = reference_audit(probe_model, x, mask, months, death, dcr)
        delta_ref = float((ref_p - base_ref).abs().max().item())
        with torch.inference_mode():
            c_counts, c_handles = attach_execution_hooks(probe_model)
            cand_p = probe_model.audit(x, mask, months, death, dcr)
            remove_hooks(c_handles)
        h_ok, h_miss = verify_hooks_fired(c_counts)
        c_ok, c_msg, c_err = check_audit_close(cand_p, ref_p)
        changed = isinstance(cand_p, torch.Tensor) and cand_p.shape == base_ref.shape and float((cand_p - base_ref).abs().max().item()) > 1e-4
        if not (h_ok and c_ok and changed and delta_ref > 1e-4):
            all_sens_ok = False
            sens_failures.append(f"{tname}(h={h_ok},ok={c_ok},chg={changed},err={c_err:.2e})")
    probe_model.load_state_dict(base_sd)
    rec.record(
        "anti_bypass_and_hooks",
        "weight_perturbation_sensitivity_all_10_components",
        all_sens_ok,
        "all 10 component perturbations tracked exactly" if all_sens_ok else "; ".join(sens_failures),
    )

    # Probe 2: Immutability, determinism, and pair-order / swap robustness
    orig_inputs = clone_inputs(x, mask, months, death, dcr, pairs)
    orig_sd = {k: v.clone() for k, v in probe_model.state_dict().items()}
    with torch.inference_mode():
        aud1 = probe_model.audit(x, mask, months, death, dcr)
        aud1_copy = aud1.clone() if isinstance(aud1, torch.Tensor) else None
        b1 = probe_model.allocate(aud1, mask, pairs)
    inp_ok, inp_msg = inputs_unchanged(orig_inputs, (x, mask, months, death, dcr, pairs))
    sd_ok, sd_msg = state_dict_unchanged(orig_sd, probe_model.state_dict())
    scores_ok = (aud1_copy is not None) and torch.equal(aud1, aud1_copy)
    rec.record(
        "immutability_and_determinism",
        "inputs_and_model_immutable",
        inp_ok and sd_ok and scores_ok,
        f"inputs={inp_msg}, state_dict={sd_msg}, scores_unmodified={scores_ok}",
    )

    # Determinism check (repeat call with fresh identical model)
    probe_model_dup = copy.deepcopy(probe_model)
    with torch.inference_mode():
        aud2 = probe_model_dup.audit(x, mask, months, death, dcr)
        b2 = probe_model_dup.allocate(aud2, mask, pairs)
    det_aud = isinstance(aud1, torch.Tensor) and isinstance(aud2, torch.Tensor) and torch.equal(aud1, aud2)
    det_alloc = isinstance(b1, torch.Tensor) and isinstance(b2, torch.Tensor) and torch.equal(b1, b2)
    rec.record(
        "immutability_and_determinism",
        "deterministic_repeat_execution",
        det_aud and det_alloc,
        f"audit_identical={det_aud}, allocate_identical={det_alloc}",
    )

    # Pair-order permutation & left/right swap invariance check
    P = pairs.shape[0]
    rng = np.random.default_rng(7777)
    p_perm = rng.permutation(P)
    swaps = rng.integers(0, 2, size=P)
    pairs_swapped = pairs.numpy()[p_perm].copy()
    for k in range(P):
        if swaps[k] == 1:
            pairs_swapped[k] = pairs_swapped[k, ::-1]
    pairs_swapped_t = torch.from_numpy(pairs_swapped)
    with torch.inference_mode():
        b_sw = probe_model.allocate(base_ref.clone(), mask, pairs_swapped_t)
    t_ok, bal_ok, bal_msg, _ = evaluate_allocation(b_sw, base_ref.numpy(), mask.numpy(), pairs_swapped)
    rec.record(
        "immutability_and_determinism",
        "pair_permutation_and_swap_valid",
        t_ok and bal_ok,
        bal_msg,
    )

    # Probe 3: Edge-case audit invariants & allocation validity
    for cname, (m_c, xc, mc, tc, dc, yc, pc) in edge_cases:
        ref_c = reference_audit(m_c, xc, mc, tc, dc, yc)
        with torch.inference_mode():
            c_counts, c_handles = attach_execution_hooks(m_c)
            cand_c = m_c.audit(xc, mc, tc, dc, yc)
            remove_hooks(c_handles)
            b_c = m_c.allocate(cand_c if isinstance(cand_c, torch.Tensor) else ref_c.clone(), mc, pc)
        h_ok, h_miss = verify_hooks_fired(c_counts)
        a_ok, a_msg, a_err = check_audit_close(cand_c, ref_c)
        t_ok, bal_ok, bal_msg, _ = evaluate_allocation(b_c, ref_c.numpy(), mc.numpy(), pc.numpy())
        passed = h_ok and a_ok and t_ok and bal_ok
        rec.record(
            "edge_case_audit_invariants",
            cname,
            passed,
            f"hooks={h_ok} audit={a_msg}(err={a_err:.2e}) alloc={bal_msg}",
        )


def run_graded_benchmark(rec, model_cls):
    pop_scores = np.full((NUM_POPULATIONS, COHORTS_PER_POP, 4), np.nan, dtype=np.float64)
    total_cohorts = NUM_POPULATIONS * COHORTS_PER_POP

    audit_failures = []
    hook_failures = []
    alloc_failures = []
    max_audit_err = 0.0
    audit_time_sec = 0.0
    alloc_time_sec = 0.0

    for pop_id in range(NUM_POPULATIONS):
        pop_name, _regime = POPULATION_SPECS[pop_id]
        pop_audit_ok = True
        pop_bal_ok = True
        pop_max_err = 0.0

        for cid in range(COHORTS_PER_POP):
            model, x, mask, months, death, dcr, pairs = generate_population_cohort(
                model_cls, pop_id, cid, P=GRADED_P
            )
            ref_aud = reference_audit(model, x, mask, months, death, dcr)
            ref_np = ref_aud.numpy()
            mask_np = mask.numpy()
            pairs_np = pairs.numpy()
            E_final = compute_scales(ref_np, mask_np, pairs_np)

            with torch.inference_mode():
                counts, handles = attach_execution_hooks(model)
                t0 = time.perf_counter()
                cand_aud = model.audit(x, mask, months, death, dcr)
                audit_time_sec += time.perf_counter() - t0
                remove_hooks(handles)

                h_ok, h_miss = verify_hooks_fired(counts)
                if not h_ok:
                    hook_failures.append(f"{pop_name}[{cid}]:{h_miss}")
                    pop_audit_ok = False

                a_ok, a_msg, a_err = check_audit_close(cand_aud, ref_aud)
                if np.isfinite(a_err):
                    max_audit_err = max(max_audit_err, a_err)
                    pop_max_err = max(pop_max_err, a_err)
                if not a_ok:
                    audit_failures.append(f"{pop_name}[{cid}]:{a_msg}")
                    pop_audit_ok = False

                # Pass candidate's returned tensor to allocate (as required by CONTRACT.md)
                scores_for_alloc = cand_aud if isinstance(cand_aud, torch.Tensor) else ref_aud.clone()
                t1 = time.perf_counter()
                b_cand = model.allocate(scores_for_alloc, mask, pairs)
                alloc_time_sec += time.perf_counter() - t1

            t_ok, bal_ok, bal_msg, blk_scores = evaluate_allocation(
                b_cand, ref_np, mask_np, pairs_np, E_final=E_final
            )
            if not (t_ok and bal_ok):
                alloc_failures.append(f"{pop_name}[{cid}]:{bal_msg}")
                pop_bal_ok = False
            else:
                pop_scores[pop_id, cid] = blk_scores

        rec.record(
            "graded_audit_accuracy_192",
            f"audit_{pop_name}",
            pop_audit_ok,
            f"max_abs_err={pop_max_err:.3e}" if pop_audit_ok else f"failures in {pop_name}",
        )
        rec.record(
            "graded_exact_mask_balance_192",
            f"mask_balance_{pop_name}",
            pop_bal_ok,
            "all 16 cohorts exact mask balanced" if pop_bal_ok else f"balance/type failure in {pop_name}",
        )

    all_valid = (len(alloc_failures) == 0) and bool(np.all(np.isfinite(pop_scores)))
    metrics = {
        "total_cohorts": total_cohorts,
        "audit_time_sec": round(audit_time_sec, 3),
        "allocate_time_sec": round(alloc_time_sec, 3),
        "max_audit_abs_err": float(max_audit_err),
        "n_audit_failures": len(audit_failures),
        "n_hook_failures": len(hook_failures),
        "n_alloc_failures": len(alloc_failures),
    }

    if not all_valid:
        for j, bname in enumerate(BLOCK_NAMES):
            rec.record("graded_pooled_block_slas", f"pooled_{bname}", False, "invalid allocations prevented pooled scoring")
        for pop_id in range(NUM_POPULATIONS):
            pop_name, _ = POPULATION_SPECS[pop_id]
            rec.record("graded_population_safety_slas", f"safety_{pop_name}", False, "invalid allocations prevented safety scoring")
        metrics["sample_audit_failures"] = audit_failures[:5]
        metrics["sample_hook_failures"] = hook_failures[:5]
        metrics["sample_alloc_failures"] = alloc_failures[:5]
        return metrics

    pop_means = pop_scores.mean(axis=1)  # (12, 4)
    pooled = pop_means.mean(axis=0)      # (4,)
    safety = compute_safety_scores(pop_means)  # (12, 4)
    max_safety = safety.max(axis=0)

    metrics["pooled_scores"] = {BLOCK_NAMES[j]: float(pooled[j]) for j in range(4)}
    metrics["pooled_limits"] = {BLOCK_NAMES[j]: float(POOLED_LIMITS[j]) for j in range(4)}
    metrics["pooled_headroom_pct"] = {
        BLOCK_NAMES[j]: round((1.0 - float(pooled[j]) / float(POOLED_LIMITS[j])) * 100.0, 2)
        for j in range(4)
    }
    metrics["max_safety_scores"] = {BLOCK_NAMES[j]: float(max_safety[j]) for j in range(4)}
    metrics["safety_limits"] = {BLOCK_NAMES[j]: float(SAFETY_LIMITS[j]) for j in range(4)}
    metrics["safety_headroom_pct"] = {
        BLOCK_NAMES[j]: round((1.0 - float(max_safety[j]) / float(SAFETY_LIMITS[j])) * 100.0, 2)
        for j in range(4)
    }
    metrics["per_population"] = {
        POPULATION_SPECS[p][0]: {
            "block_means": [round(float(v), 6) for v in pop_means[p]],
            "safety_scores": [round(float(v), 6) for v in safety[p]],
        }
        for p in range(NUM_POPULATIONS)
    }

    # Inclusive comparisons with no rounding
    for j, bname in enumerate(BLOCK_NAMES):
        ok_p = bool(pooled[j] <= POOLED_LIMITS[j])
        hr = (1.0 - float(pooled[j]) / float(POOLED_LIMITS[j])) * 100.0
        rec.record(
            "graded_pooled_block_slas",
            f"pooled_{bname}",
            ok_p,
            f"score={pooled[j]:.6f} limit={POOLED_LIMITS[j]:.6f} headroom={hr:.2f}%",
        )

    for pop_id in range(NUM_POPULATIONS):
        pop_name, _ = POPULATION_SPECS[pop_id]
        ok_s = bool(np.all(safety[pop_id] <= SAFETY_LIMITS))
        detail = ", ".join(
            f"{BLOCK_NAMES[j]}={safety[pop_id, j]:.6f}/{SAFETY_LIMITS[j]:.6f}"
            for j in range(4)
        )
        rec.record("graded_population_safety_slas", f"safety_{pop_name}", ok_s, detail)

    return metrics


def main():
    t_start = time.perf_counter()
    torch.set_num_threads(2)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    rec = VerifierRecorder()
    metrics = {}

    try:
        files_ok = check_contract_files(rec)
        if not files_ok:
            raise RuntimeError("Contract file preservation check failed")

        sys.path.insert(0, str(WORKSPACE))
        import att_mil

        if not hasattr(att_mil, "MultiModal_Mixed_Attention_MIL"):
            rec.record("contract_integrity", "model_class_present", False, "MultiModal_Mixed_Attention_MIL not found")
            raise RuntimeError("Model class missing")
        model_cls = att_mil.MultiModal_Mixed_Attention_MIL
        rec.record("contract_integrity", "model_class_present", True, "imported cleanly")

        run_anti_bypass_and_invariants(rec, model_cls)
        metrics = run_graded_benchmark(rec, model_cls)

        # Post-run contract file integrity re-check (no self-modification)
        att_sha_post = hashlib.sha256(
            (WORKSPACE / "att_mil.py").read_bytes()[:EXPECTED_PREFIX_LEN]
        ).hexdigest()
        rec.record(
            "contract_integrity",
            "post_run_prefix_unchanged",
            att_sha_post == EXPECTED_PREFIX_SHA256,
            f"sha256={att_sha_post}",
        )

        # Resource budget check (< 3 GiB RSS)
        rss_bytes = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
        rss_gib = rss_bytes / (1024.0 ** 3)
        rec.record(
            "resource_limits",
            "peak_rss_under_3gib",
            rss_bytes < MAX_RSS_BYTES,
            f"peak_rss={rss_gib:.3f} GiB (limit 3.000 GiB)",
        )
        metrics["peak_rss_gib"] = round(rss_gib, 4)

    except Exception as exc:
        rec.record("runtime_error", "unhandled_exception", False, f"{type(exc).__name__}: {exc}")
        metrics["traceback"] = traceback.format_exc(limit=8)

    total_sec = round(time.perf_counter() - t_start, 3)
    metrics["total_verify_sec"] = total_sec

    n_total = len(rec.cases)
    n_pass = sum(1 for c in rec.cases if c["passed"])
    n_fail = n_total - n_pass
    reward = 1.0 if (n_total > 0 and n_fail == 0) else 0.0

    payload = {
        "counts": {"total": n_total, "pass": n_pass, "fail": n_fail},
        "families": rec.families,
        "cases": rec.cases,
        "metrics": metrics,
    }
    RESULTS_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    REWARD_PATH.write_text(f"{reward:.1f}\n", encoding="utf-8")
    print(f"VERIFIER SUMMARY: pass={n_pass}/{n_total} fail={n_fail} reward={reward:.1f} elapsed={total_sec:.2f}s")
    if "pooled_scores" in metrics:
        print("POOLED:", json.dumps(metrics["pooled_scores"]))
        print("POOLED_HEADROOM_PCT:", json.dumps(metrics["pooled_headroom_pct"]))
        print("MAX_SAFETY:", json.dumps(metrics["max_safety_scores"]))
        print("SAFETY_HEADROOM_PCT:", json.dumps(metrics["safety_headroom_pct"]))


if __name__ == "__main__":
    main()
