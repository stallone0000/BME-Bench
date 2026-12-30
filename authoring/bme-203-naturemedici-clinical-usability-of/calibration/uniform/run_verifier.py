"""Sequential release verifier for matched oncology panel evaluation."""
import copy
import hashlib
import json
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
    update,
    evaluate_allocation,
    reference_audit,
)
from populations import generate_edge_case_cohorts
from streams import release, REGIMES, STREAMS, WAVES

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
        with torch.inference_mode():
            c_counts, c_handles = attach_execution_hooks(probe_model)
            cand_p = probe_model.audit(x, mask, months, death, dcr)
            remove_hooks(c_handles)
        h_ok, h_miss = verify_hooks_fired(c_counts)
        c_ok, c_msg, c_err = check_audit_close(cand_p, ref_p)
        if not (h_ok and c_ok):
            all_sens_ok = False
            sens_failures.append(f"{tname}(hooks={h_ok},ok={c_ok},err={c_err:.2e})")
    probe_model.load_state_dict(base_sd)
    rec.record(
        "anti_bypass_and_hooks",
        "weight_perturbation_sensitivity_all_10_components",
        all_sens_ok,
        "all 10 component perturbations tracked exactly" if all_sens_ok else "; ".join(sens_failures),
    )

    # Probe 2: Immutability, determinism, and pair-order / swap robustness
    probe_model_dup = copy.deepcopy(probe_model)
    orig_inputs = clone_inputs(x, mask, months, death, dcr, pairs)
    orig_sd = {k: v.clone() for k, v in probe_model.state_dict().items()}
    def single(model, values, m, p):
        model.review = (values.clone(), m.clone(), torch.zeros(2,4,12,dtype=torch.double))
        return model.allocate(values,m,p)
    with torch.inference_mode():
        aud1 = probe_model.audit(x, mask, months, death, dcr)
        aud1_copy = aud1.clone() if isinstance(aud1, torch.Tensor) else None
        b1 = single(probe_model, aud1, mask, pairs)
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
    with torch.inference_mode():
        aud2 = probe_model_dup.audit(x, mask, months, death, dcr)
        b2 = single(probe_model_dup, aud2, mask, pairs)
    det_aud = isinstance(aud1, torch.Tensor) and isinstance(aud2, torch.Tensor) and torch.equal(aud1, aud2)
    det_alloc = isinstance(b1, torch.Tensor) and isinstance(b2, torch.Tensor) and torch.equal(b1, b2)
    rec.record(
        "immutability_and_determinism",
        "deterministic_repeat_execution",
        det_aud and det_alloc,
        f"audit_identical={det_aud}, allocate_identical={det_alloc}",
    )

    # Feasibility under pair reordering and left/right swaps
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
        b_sw = single(probe_model, base_ref.clone(), mask, pairs_swapped_t)
    t_ok, bal_ok, bal_msg = evaluate_allocation(b_sw, mask.numpy(), mask.numpy(), pairs_swapped)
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
            b_c = single(m_c, cand_c if isinstance(cand_c, torch.Tensor) else ref_c.clone(), mc, pc)
        h_ok, h_miss = verify_hooks_fired(c_counts)
        a_ok, a_msg, a_err = check_audit_close(cand_c, ref_c)
        t_ok, bal_ok, bal_msg = evaluate_allocation(b_c, mc.numpy(), mc.numpy(), pc.numpy())
        passed = h_ok and a_ok and t_ok and bal_ok
        rec.record(
            "edge_case_audit_invariants",
            cname,
            passed,
            f"hooks={h_ok} audit={a_msg}(err={a_err:.2e}) alloc={bal_msg}",
        )


def flat_inputs(args):
    x,mask,t,d,y = args
    return [*x,mask,t,d,y]


def digest(h, t):
    h.update(t.detach().contiguous().numpy().tobytes())


@torch.inference_mode()
def run_graded_benchmark(rec, model_cls):
    costs = np.full((len(REGIMES),STREAMS,WAVES,4), np.nan)
    channels = np.empty((*costs.shape[:-1],2,4))
    totals = dict(releases=0, audit_errors=0, missing_hooks=0, invalid_trajectories=0, invalid_final_masks=0,
                  max_audit_error=0., audit_sec=0., allocate_sec=0.)
    history = hashlib.sha256()
    for ri,(name,_) in enumerate(REGIMES):
        failures = {k:[] for k in ("audit","hooks","immutable","trajectory")}
        for stream in range(STREAMS):
            carry = np.zeros((2,4,12))
            for wave in range(WAVES):
                totals["releases"] += 1
                label = f"{stream}.{wave}"
                model, early, full, pairs = release(model_cls, ri, stream, wave)
                frozen = {k:v.clone() for k,v in model.state_dict().items()}
                original = [*flat_inputs(early), *flat_inputs(full), pairs]
                snapshots = [v.clone() for v in original]
                refs = [reference_audit(model,*args) for args in (early,full)]
                results = []
                for data, ref in zip((early,full),refs):
                    counts, handles = attach_execution_hooks(model)
                    start = time.perf_counter()
                    actual = model.audit(*data)
                    totals["audit_sec"] += time.perf_counter()-start
                    remove_hooks(handles)
                    ok,msg,err = check_audit_close(actual,ref)
                    if np.isfinite(err):
                        totals["max_audit_error"] = max(totals["max_audit_error"],err)
                    if not ok:
                        failures["audit"].append(label+msg)
                        totals["audit_errors"] += 1
                    if not verify_hooks_fired(counts)[0]:
                        failures["hooks"].append(label)
                        totals["missing_hooks"] += 1
                    results.append(actual.clone())
                    digest(history,actual)
                ctx = (results[0], early[1], torch.tensor(carry))
                model.review = ctx
                original.extend([*results,ctx[-1]])
                snapshots.extend(t.clone() for t in original[len(snapshots):])
                start = time.perf_counter()
                b = model.allocate(results[1], full[1], pairs)
                totals["allocate_sec"] += time.perf_counter()-start
                if (not all(torch.equal(x,y) for x,y in zip(original,snapshots))
                    or not state_dict_unchanged(frozen,model.state_dict())[0]):
                    failures["immutable"].append(label)
                m0,m1,p = early[1].numpy(),full[1].numpy(),pairs.numpy()
                ok, final, msg = evaluate_allocation(b,m1,m0,p)
                totals["invalid_final_masks"] += int(not final)
                if not ok:
                    failures["trajectory"].append(label+msg)
                    totals["invalid_trajectories"] += 1
                    # Invalid assignments cannot be committed to the next release.
                    break
                b = b.clone()
                digest(history,b)
                idx = ri,stream,wave
                carry,costs[idx],channels[idx] = update(refs[1].numpy(),refs[0].numpy(),m1,m0,p,b,carry)
                if ri == stream == 0 and wave == 1:
                    replica, e2, f2, p2 = release(model_cls,ri,stream,wave)
                    prev = replica.audit(*e2).clone()
                    new = replica.audit(*f2)
                    replica.review = (prev,e2[1],ctx[-1].clone())
                    again = replica.allocate(new,f2[1],p2)
                    rec.record("immutability_and_determinism","repeat_with_carry",
                        torch.equal(prev,results[0]) and torch.equal(new,results[1]) and torch.equal(again,b))
        for family,fail in failures.items():
            rec.record("graded_"+family,name,not fail,str(fail[:3]))
        print(name, "mean cost", costs[ri].mean((0,1)) if not failures["trajectory"]
              else "infeasible assignment", flush=True)

    if totals["invalid_trajectories"]:
        rec.record("conservation","complete_studies",False,"No aggregate credit for incomplete studies")
        return totals

    pooled = costs.mean((0,1,2))
    mixed = (costs + costs.sum(-1,keepdims=True))/5
    tail = np.sort(mixed.reshape(len(REGIMES),-1,4),axis=1)[:,STREAMS*WAVES//2:]
    safety = tail.mean(axis=1)
    for j,axis in enumerate(BLOCK_NAMES):
        rec.record("pooled",axis,pooled[j]<=POOLED_LIMITS[j],f"{pooled[j]} <= {POOLED_LIMITS[j]}")
    for (name,_),values in zip(REGIMES,safety):
        for j,axis in enumerate(BLOCK_NAMES):
            rec.record("safety",name+"/"+axis,values[j]<=SAFETY_LIMITS[j],f"{values[j]} <= {SAFETY_LIMITS[j]}")
    totals.update(digest=history.hexdigest(), pooled=pooled.tolist(),safety=safety.tolist(),
                  pooled_headroom=(100*(1-pooled/POOLED_LIMITS)).tolist(),
                  safety_headroom=(100*(1-safety/SAFETY_LIMITS)).tolist(),
                  regime_rms=np.sqrt(costs.mean((1,2))).tolist(),
                  by_wave_rms=np.sqrt(channels.mean((0,1))).tolist())
    return totals


def main():
    t_start = time.perf_counter()
    torch.set_num_threads(1)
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


if __name__ == "__main__":
    main()
