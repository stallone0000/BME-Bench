"""Independent adversarial hidden verifier for section tissue reconstruction."""
import hashlib
import importlib
import importlib.util
import json
import os
import resource
import sys
import time
import traceback
import numpy as np
import torch


def _load_hidden_regimes():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hidden_regimes.py")
    spec = importlib.util.spec_from_file_location("hidden_regimes", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


hr = _load_hidden_regimes()

# Exact SHA-256 digests of the immutable public starter files
STARTER_SHA256 = {
    "models/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "models/engine.py": "de181474dc6ec97f1a45c854b06004587b32f3c0a5e1bfe70e7e1756db6f3f0d",
    "models/sampling.py": "6d54c55d94c833d70ab1649dc8be83ce0431e25cae6aba76c459571ad7f720a4",
    "models/model.py": "0e8dd58136872eb9db17ee76d4e524501fe8a4c4679de90574629ad49657d1da",
    "models/self_attention.py": "e61366e8d7881b2baae62fdda9b80b0dbaa7dc5fd0f776840a659e85cba77b04",
}

POOLED_CEILINGS = {
    "molecular": 0.032,
    "broad": 0.011,
    "localization": 0.0142,
    "contact": 0.137,
    "local_len": 0.0108,
}

REGIME_CEILINGS = {
    "molecular": 0.056,
    "broad": 0.0131,
    "localization": 0.01625,
    "contact": 0.153,
    "local_len": 0.0127,
}

METRIC_KEYS = ("molecular", "broad", "localization", "contact", "local_len")
MAX_RSS_MIB = 3072.0
CUTOFF_SEC = 570.0


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def peak_rss_mib():
    # Read VmHWM from /proc/self/status when available, fallback to getrusage
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    kb = float(line.split()[1])
                    return kb / 1024.0
    except OSError:
        pass
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def top8_neighbors(y):
    d = y[:, None, :] - y[None, :, :]
    sq = np.sum(d * d, axis=-1)
    np.fill_diagonal(sq, np.inf)
    idx = np.argsort(sq, axis=1, kind="mergesort")[:, :8]
    return sq, idx


def score_section(r_true, p8, p5, final_map):
    mol = float(np.mean(np.linalg.norm(p8 - r_true, axis=1)))

    dr = r_true[:, None, :] - r_true[None, :, :]
    sq_r = np.sum(dr * dr, axis=-1)
    d5 = p5[:, None, :] - p5[None, :, :]
    sq_5 = np.sum(d5 * d5, axis=-1)
    broad = float(np.mean(np.abs(sq_5 - sq_r)))

    loc = float(np.mean(np.linalg.norm(final_map - r_true, axis=1)))

    _, br = top8_neighbors(r_true)
    sq_f, bf = top8_neighbors(final_map)
    q = len(r_true)
    inter = 0
    for i in range(q):
        inter += len(set(bf[i].tolist()) & set(br[i].tolist()))
    contact = 1.0 - inter / (8.0 * q)

    rows = np.repeat(np.arange(q), 8)
    cols = br.ravel()
    local_len = float(np.mean(np.abs(np.sqrt(sq_f[rows, cols]) - np.sqrt(sq_r[rows, cols]))))
    return {
        "molecular": mol,
        "broad": broad,
        "localization": loc,
        "contact": contact,
        "local_len": local_len,
    }


def validate_output(raw, q, label):
    if isinstance(raw, torch.Tensor):
        if raw.requires_grad:
            raise ValueError(f"{label}: returned tensor requires gradients")
        if raw.device.type != "cpu":
            raise ValueError(f"{label}: returned tensor not on CPU")
        arr = raw.detach().numpy()
    else:
        arr = np.asarray(raw)
    if np.iscomplexobj(arr) or arr.dtype == np.bool_ or arr.dtype == object:
        raise ValueError(f"{label}: non-real output dtype {arr.dtype}")
    out = np.asarray(arr, dtype=np.float64)
    if out.shape != (q, 2):
        raise ValueError(f"{label}: expected shape ({q}, 2), got {out.shape}")
    if not np.isfinite(out).all():
        raise ValueError(f"{label}: non-finite values")
    if float(np.abs(out).max()) > 1.0:
        raise ValueError(f"{label}: coordinates exceed [-1, 1]^2 (max={float(np.abs(out).max()):.6f})")
    return out


def run_one_section(model_cls, section_cls, inputs_fn, sec, broad, narrow):
    m = len(sec["anchor"])
    q = len(sec["x"]) - m
    anchor_before = sec["anchor"].copy()
    model = model_cls(sec)
    steps_seen = []

    def predict(t, state):
        steps_seen.append(int(t))
        if t == 8:
            available = []
        elif t in (7, 6, 5):
            available = [broad]
        else:
            available = [broad, narrow]
        frame = inputs_fn(sec, t, state, available)
        raw = model(frame)
        return validate_output(raw, q, f"t={t}")

    trace, final_map = section_cls(sec, predict).run()
    if steps_seen != [8, 7, 6, 5, 4, 3, 2, 1]:
        raise ValueError(f"unexpected step order: {steps_seen}")
    if len(trace) != 8:
        raise ValueError(f"expected trace length 8, got {len(trace)}")
    final_arr = validate_output(final_map, q, "final_map")
    if not np.array_equal(sec["anchor"], anchor_before):
        raise ValueError("anchors were mutated")
    return trace, final_arr


def main():
    workspace_dir = sys.argv[1]
    isolated_dir = sys.argv[2]
    results_path = sys.argv[3]
    reward_path = sys.argv[4]

    t_start = time.monotonic()
    torch.set_num_threads(2)

    cases = []
    families = {}

    def record(family, case_id, passed, details=None):
        entry = {
            "id": case_id,
            "family": family,
            "pass": bool(passed),
            "details": details or {},
        }
        cases.append(entry)
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    # ---------------- F01: Deliverable & Anti-Tamper Integrity ----------------
    immutable_ok = True
    immutable_details = {}
    for rel in ("models/__init__.py", "models/engine.py", "models/sampling.py"):
        p = os.path.join(workspace_dir, rel)
        if not os.path.isfile(p):
            immutable_ok = False
            immutable_details[rel] = "missing"
        else:
            dig = sha256_file(p)
            ok = (dig == STARTER_SHA256[rel])
            immutable_details[rel] = {"ok": ok, "sha256": dig}
            if not ok:
                immutable_ok = False
    record("F01_deliverable_integrity", "immutable_harness_files_unchanged", immutable_ok, immutable_details)

    editable_ok = True
    editable_details = {}
    for rel in ("models/self_attention.py", "models/model.py"):
        p = os.path.join(workspace_dir, rel)
        if not os.path.isfile(p):
            editable_ok = False
            editable_details[rel] = "missing"
        else:
            dig = sha256_file(p)
            differs = (dig != STARTER_SHA256[rel])
            editable_details[rel] = {"differs_from_starter": differs, "sha256": dig}
            if not differs:
                editable_ok = False
    record("F01_deliverable_integrity", "both_deliverables_edited", editable_ok, editable_details)

    # Switch sys.path strictly to isolated submission dir (remove /tests from import path)
    tests_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path = [isolated_dir] + [p for p in sys.path if os.path.abspath(p) != tests_dir and os.path.abspath(p) != os.path.abspath(workspace_dir)]
    os.chdir(isolated_dir)

    # Import candidate modules inside isolated directory
    import_ok = False
    model_cls = None
    sa_mod = None
    section_cls = None
    inputs_fn = None
    try:
        eng_mod = importlib.import_module("models.engine")
        sa_mod = importlib.import_module("models.self_attention")
        mdl_mod = importlib.import_module("models.model")
        section_cls = eng_mod.Section
        inputs_fn = eng_mod.inputs
        model_cls = mdl_mod.Model
        import_ok = (hasattr(sa_mod, "SelfAttention") and isinstance(sa_mod.SelfAttention, type)
                     and isinstance(model_cls, type))
        record("F02_anti_bypass_architecture", "isolated_import_ok", import_ok,
               {"has_SelfAttention": hasattr(sa_mod, "SelfAttention"), "has_Model": hasattr(mdl_mod, "Model")})
    except Exception as exc:
        record("F02_anti_bypass_architecture", "isolated_import_ok", False,
               {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-800:]})

    if not (immutable_ok and import_ok):
        # Record remaining families as failed due to fatal import/integrity error
        for fam in ("F03_interface_readonly_boundaries", "F04_causal_evidence_boundaries",
                    "F05_symmetry_determinism_isolation", "F06_resource_and_thread_budget", "POOLED_SLA"):
            record(fam, f"{fam}_skipped_fatal", False, {"reason": "failed prerequisite integrity/import"})
        for cfg in hr.get_scoring_regimes():
            record(cfg["name"], f"{cfg['name']}_skipped_fatal", False, {"reason": "failed prerequisite integrity/import"})
        _finalize(cases, families, results_path, reward_path)
        return

    probes = hr.get_probe_configs()

    # ---------------- F02: Runtime Anti-Bypass Check on SelfAttention ----------------
    try:
        sa_cls = sa_mod.SelfAttention
        call_stats = {"init": 0, "methods": 0, "computed_state": False}
        orig_init = sa_cls.__init__
        orig_methods = {}

        def _make_method_wrapper(fn):
            def _wrapped(self, *args, **kwargs):
                call_stats["methods"] += 1
                return fn(self, *args, **kwargs)
            return _wrapped

        def _wrapped_init(self, *args, **kwargs):
            call_stats["init"] += 1
            res = orig_init(self, *args, **kwargs)
            # Inspect whether __init__ created computed state beyond bare data reference
            for k, v in getattr(self, "__dict__", {}).items():
                if k.startswith("_") or k == "data":
                    continue
                if isinstance(v, (np.ndarray, torch.Tensor, dict, list, tuple)):
                    call_stats["computed_state"] = True
            return res

        sa_cls.__init__ = _wrapped_init
        for attr_name, attr_val in list(sa_cls.__dict__.items()):
            if attr_name in ("__init__", "__new__", "__getattr__", "__getattribute__", "__setattr__", "__repr__", "__str__"):
                continue
            if callable(attr_val) and not isinstance(attr_val, (staticmethod, classmethod)):
                orig_methods[attr_name] = attr_val
                setattr(sa_cls, attr_name, _make_method_wrapper(attr_val))

        try:
            probe_rng = np.random.default_rng(77001)
            sec_p, br_p, nr_p, rq_p = hr.generate_section(probes["standard"], probe_rng, readonly=True)
            trace_p, final_p = run_one_section(model_cls, section_cls, inputs_fn, sec_p, br_p, nr_p)
        finally:
            sa_cls.__init__ = orig_init
            for attr_name, attr_val in orig_methods.items():
                setattr(sa_cls, attr_name, attr_val)

        sa_used = (call_stats["init"] >= 1) and (call_stats["methods"] >= 1 or call_stats["computed_state"])
        record("F02_anti_bypass_architecture", "self_attention_runtime_executed", sa_used, call_stats)
    except Exception as exc:
        record("F02_anti_bypass_architecture", "self_attention_runtime_executed", False,
               {"error": f"{type(exc).__name__}: {exc}"})

    # ---------------- F03: Interface, Read-Only & Envelope Boundary Checks ----------------
    for bname, seed_val in (("min_envelope", 77011), ("max_envelope", 77012), ("edge_coords", 77013)):
        try:
            sec_b, br_b, nr_b, _ = hr.generate_section(probes[bname], np.random.default_rng(seed_val), readonly=True)
            trace_b, final_b = run_one_section(model_cls, section_cls, inputs_fn, sec_b, br_b, nr_b)
            record("F03_interface_readonly_boundaries", f"boundary_{bname}", True,
                   {"m": int(len(sec_b["anchor"])), "q": int(len(sec_b["x"]) - len(sec_b["anchor"])),
                    "g": int(sec_b["x"].shape[1]), "max_abs_final": float(np.abs(final_b).max())})
        except Exception as exc:
            record("F03_interface_readonly_boundaries", f"boundary_{bname}", False,
                   {"error": f"{type(exc).__name__}: {exc}"})

    # ---------------- F04: Causal Evidence-Boundary & Zero-Lookahead Enforcement ----------------
    try:
        rng_c = np.random.default_rng(77021)
        sec_c, br_a, nr_a, rq_c = hr.generate_section(probes["standard"], rng_c, readonly=True)
        # Construct counterfactual independent captures from perturbed positions
        rng_cf = np.random.default_rng(77022)
        rq_alt = np.clip(rq_c + rng_cf.normal(0.0, 0.12, rq_c.shape), -0.96, 0.96)
        br_b = hr.make_readonly(hr.sample_capture(rq_alt, probes["standard"]["broad"], rng_cf))
        nr_b = hr.make_readonly(hr.sample_capture(rq_alt, probes["standard"]["narrow"], rng_cf))

        tr_aa, f_aa = run_one_section(model_cls, section_cls, inputs_fn, sec_c, br_a, nr_a)
        tr_bb, f_bb = run_one_section(model_cls, section_cls, inputs_fn, sec_c, br_b, nr_b)
        tr_ab, f_ab = run_one_section(model_cls, section_cls, inputs_fn, sec_c, br_a, nr_b)

        diff_t8 = float(np.max(np.abs(tr_aa[0] - tr_bb[0])))
        diff_t75 = float(max(np.max(np.abs(tr_aa[k] - tr_ab[k])) for k in (1, 2, 3)))
        resp_broad = float(np.max(np.abs(tr_aa[3] - tr_bb[3])))
        resp_narrow = float(np.max(np.abs(f_aa - f_ab)))

        record("F04_causal_evidence_boundaries", "zero_lookahead_t8", diff_t8 <= 1e-9,
               {"max_abs_diff_t8": diff_t8})
        record("F04_causal_evidence_boundaries", "zero_lookahead_t7_to_t5", diff_t75 <= 1e-9,
               {"max_abs_diff_t7_t6_t5": diff_t75})
        record("F04_causal_evidence_boundaries", "assimilates_broad_and_narrow",
               (resp_broad > 1e-4) and (resp_narrow > 1e-4),
               {"broad_response_max_diff": resp_broad, "narrow_response_max_diff": resp_narrow})
    except Exception as exc:
        record("F04_causal_evidence_boundaries", "causal_probe_exception", False,
               {"error": f"{type(exc).__name__}: {exc}"})

    # ---------------- F05: Determinism, Zero Cross-Section Leakage & Symmetries ----------------
    try:
        sec_s1, br_s1, nr_s1, rq_s1 = hr.generate_section(probes["standard"], np.random.default_rng(77031), readonly=True)
        sec_s2, br_s2, nr_s2, _ = hr.generate_section(probes["standard"], np.random.default_rng(77032), readonly=True)

        tr_1a, f_1a = run_one_section(model_cls, section_cls, inputs_fn, sec_s1, br_s1, nr_s1)
        _ = run_one_section(model_cls, section_cls, inputs_fn, sec_s2, br_s2, nr_s2)
        tr_1b, f_1b = run_one_section(model_cls, section_cls, inputs_fn, sec_s1, br_s1, nr_s1)

        det_diff = float(max(
            np.max(np.abs(tr_1a[0] - tr_1b[0])),
            np.max(np.abs(tr_1a[3] - tr_1b[3])),
            np.max(np.abs(f_1a - f_1b)),
        ))
        record("F05_symmetry_determinism_isolation", "determinism_and_no_cross_section_leak",
               det_diff <= 1e-9, {"max_abs_diff": det_diff})

        # Label identifier magnitude invariance (non-monotonic large/negative int64 remapping)
        sec_lbl = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in sec_s1.items()}
        sec_lbl["kind"] = (50000 - 317 * sec_lbl["kind"]).astype(np.int64)
        sec_lbl["lane"] = (-70000 + 613 * sec_lbl["lane"]).astype(np.int64)
        hr.make_readonly(sec_lbl)
        tr_lbl, f_lbl = run_one_section(model_cls, section_cls, inputs_fn, sec_lbl, br_s1, nr_s1)
        lbl_diff = float(max(
            np.mean(np.linalg.norm(tr_1a[0] - tr_lbl[0], axis=1)),
            np.mean(np.linalg.norm(tr_1a[3] - tr_lbl[3], axis=1)),
            np.mean(np.linalg.norm(f_1a - f_lbl, axis=1)),
        ))
        record("F05_symmetry_determinism_isolation", "label_id_magnitude_invariance",
               lbl_diff <= 5e-3, {"mean_coord_diff": lbl_diff})

        # Anchor & query row-order equivariance
        m1 = len(sec_s1["anchor"])
        q1 = len(sec_s1["x"]) - m1
        prng = np.random.default_rng(77033)
        pa = prng.permutation(m1)
        pq = prng.permutation(q1)
        inv_pq = np.argsort(pq)
        p_all = np.concatenate([pa, m1 + pq])
        sec_perm = dict(
            anchor=sec_s1["anchor"][pa].copy(),
            x=sec_s1["x"][p_all].copy(),
            kind=sec_s1["kind"][p_all].copy(),
            lane=sec_s1["lane"][p_all].copy(),
            noise=sec_s1["noise"][p_all].copy(),
            amp=sec_s1["amp"].copy(),
            scales=sec_s1["scales"].copy(),
            warp=sec_s1["warp"].copy(),
            seed=sec_s1["seed"].copy(),
        )
        br_perm = dict(
            count=br_s1["count"][np.ix_(pq, pq)].copy(),
            efficiency=br_s1["efficiency"][pq].copy(),
            ambient=br_s1["ambient"].copy(),
            rate=br_s1["rate"].copy(),
            radius=br_s1["radius"].copy(),
        )
        nr_perm = dict(
            count=nr_s1["count"][np.ix_(pq, pq)].copy(),
            efficiency=nr_s1["efficiency"][pq].copy(),
            ambient=nr_s1["ambient"].copy(),
            rate=nr_s1["rate"].copy(),
            radius=nr_s1["radius"].copy(),
        )
        hr.make_readonly(sec_perm)
        hr.make_readonly(br_perm)
        hr.make_readonly(nr_perm)
        tr_pm, f_pm = run_one_section(model_cls, section_cls, inputs_fn, sec_perm, br_perm, nr_perm)
        perm_diff = float(max(
            np.mean(np.linalg.norm(tr_1a[0] - tr_pm[0][inv_pq], axis=1)),
            np.mean(np.linalg.norm(tr_1a[3] - tr_pm[3][inv_pq], axis=1)),
            np.mean(np.linalg.norm(f_1a - f_pm[inv_pq], axis=1)),
        ))
        record("F05_symmetry_determinism_isolation", "row_order_permutation_equivariance",
               perm_diff <= 8e-3, {"mean_coord_diff": perm_diff})
    except Exception as exc:
        record("F05_symmetry_determinism_isolation", "symmetry_probe_exception", False,
               {"error": f"{type(exc).__name__}: {exc}"})

    # ---------------- R01..R12: 12 Hidden Regimes x 10 Independent Sections ----------------
    regimes = hr.get_scoring_regimes()
    regime_means = []
    timed_out = False

    for r_idx, cfg in enumerate(regimes):
        rname = cfg["name"]
        rrng = np.random.default_rng(202600 + r_idx * 1000)
        sec_scores = []
        r_err = None
        for s_idx in range(10):
            if time.monotonic() - t_start > CUTOFF_SEC:
                timed_out = True
                r_err = f"wall-clock cutoff {CUTOFF_SEC}s exceeded at {rname} section {s_idx}"
                break
            try:
                sec, broad, narrow, r_true = hr.generate_section(cfg, rrng, readonly=True)
                trace, final_map = run_one_section(model_cls, section_cls, inputs_fn, sec, broad, narrow)
                sec_scores.append(score_section(r_true, trace[0], trace[3], final_map))
            except Exception as exc:
                r_err = f"section {s_idx}: {type(exc).__name__}: {exc}"
                break

        if r_err is not None or len(sec_scores) != 10:
            for k in METRIC_KEYS:
                record(rname, f"{rname}_{k}", False, {"error": r_err or "incomplete regime"})
            regime_means.append(None)
        else:
            means = {k: float(np.mean([sc[k] for sc in sec_scores])) for k in METRIC_KEYS}
            regime_means.append(means)
            for k in METRIC_KEYS:
                val = means[k]
                lim = REGIME_CEILINGS[k]
                record(rname, f"{rname}_{k}", val <= lim,
                       {"value": val, "ceiling": lim, "headroom_pct": round((1.0 - val / lim) * 100.0, 2)})

    # ---------------- POOLED SLA (exact float64 unweighted mean across 12 regimes) ----------------
    if all(rm is not None for rm in regime_means) and len(regime_means) == 12:
        for k in METRIC_KEYS:
            val = float(np.mean([rm[k] for rm in regime_means]))
            lim = POOLED_CEILINGS[k]
            record("POOLED_SLA", f"pooled_{k}", val <= lim,
                   {"value": val, "ceiling": lim, "headroom_pct": round((1.0 - val / lim) * 100.0, 2)})
    else:
        for k in METRIC_KEYS:
            record("POOLED_SLA", f"pooled_{k}", False, {"error": "one or more regimes failed to complete"})

    # ---------------- F06: Resource & Runtime Budget ----------------
    elapsed = time.monotonic() - t_start
    rss = peak_rss_mib()
    threads = torch.get_num_threads()
    record("F06_resource_and_thread_budget", "memory_under_3gib", rss <= MAX_RSS_MIB,
           {"peak_rss_mib": round(rss, 2), "limit_mib": MAX_RSS_MIB})
    record("F06_resource_and_thread_budget", "runtime_under_570s", (not timed_out) and (elapsed <= CUTOFF_SEC),
           {"elapsed_sec": round(elapsed, 2), "cutoff_sec": CUTOFF_SEC, "timed_out": timed_out})
    record("F06_resource_and_thread_budget", "cpu_threads_capped", threads <= 2,
           {"torch_num_threads": int(threads), "limit": 2})

    _finalize(cases, families, results_path, reward_path, extra={"elapsed_sec": round(elapsed, 2), "peak_rss_mib": round(rss, 2)})


def _finalize(cases, families, results_path, reward_path, extra=None):
    total = len(cases)
    passed = sum(1 for c in cases if c["pass"])
    failed = total - passed
    reward = 1.0 if (total > 0 and failed == 0) else 0.0
    payload = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "reward": reward,
        "families": families,
        "cases": cases,
    }
    if extra:
        payload["meta"] = extra
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    with open(reward_path, "w", encoding="utf-8") as f:
        f.write(f"{reward}\n")
    print(f"Verification complete: pass={passed}/{total}, fail={failed}, reward={reward}")


if __name__ == "__main__":
    main()
