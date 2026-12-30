from pathlib import Path
root=Path(__file__).resolve().parents[1]
task=root.parents[1]/'tasks'/root.name
s=(root/'dev/pilot1.py').read_text().replace('[1.06,1.08,1.07,1.07,1.04,1.09]','[1.095,1.04,1.04,1.06,.97,1.14]')
s=s.replace('def generate_workload(cfg):','def stream(cfg):')
# Materialize two disjoint inputs. Sample EEG as each run arrives.
a=s.index('    p6 = {')
b=s.index('    truth = ',a)
fields=s[a:b]
s=s[:a]+'''        if r in (3,5):
            snapshot = {k: v.copy() if isinstance(v,np.ndarray) else v for k,v in p6.items()}
            snapshot["seen"] = r+1
            for k in ("gain","pickup","diode"):
                snapshot[k][r+1:] = 0.
            yield snapshot
    yield {"e": e, "Z": Z}


'''+s[s.index('def build_six',b):]
s=s.replace('    idx_n = np.arange(N)\n\n    for r in range(R):','    idx_n = np.arange(N)\n'+fields+'\n    for r in range(R):')
s=s.replace('    diode = phase + mixing @ common.T + sigma*rng.normal(size=(R,N))','''    diode = np.zeros_like(phase)
    optical_rng = np.random.default_rng([DRAW_SEED,cfg["seed"],1])''')
s=s.replace('        x = rng.standard_normal((N, J, D))','''        diode[r] = phase[r] + common @ mixing[r] + sigma*optical_rng.normal(size=N)
        x = rng.standard_normal((N, J, D))''')
a=s.index('    for name, cfg in edge_specs:')
b=s.index('        # ---- Render final',a)
s=s[:a]+'''    for name, cfg in edge_specs:
        samples = stream(cfg)
        for deadline in (4,6):
            data = next(samples)
            if name == "edge_zero_rho_zero_adapt":
                data["flip"][0] = 1.
                data["flip"][1] = 0.
            first = release(rec, fam, f"{name}_seen{deadline}", infer_fn, data)
            if first is not None and name in ("edge_singleton_N1","edge_near_zero_init_and_sparse"):
                second = release(rec, fam, f"{name}_repeat{deadline}", infer_fn, data)
                if second is not None:
                    diff = max(np.abs(a-b).max() for a,b in zip(first,second))
                    rec.record(fam, f"{name}_determinism{deadline}", diff<=DETERMINISM_TOL,
                               f"maximum difference {diff:.3e}")


def release(rec, fam, name, infer_fn, data):
    before = hash_input_dict(data)
    n = data["eeg"].shape[1]
    try:
        result = infer_fn(data)
        prob, coords, ok, msg = validate_infer_output(result, n)
        if before != hash_input_dict(data):
            ok, msg = False, "input changed"
    except Exception as exc:
        ok, msg = False, f"{type(exc).__name__} {exc}"
    rec.record(fam, name, ok, msg)
    if ok:
        return prob, coords


def run_six_regimes(rec: CaseRecorder, infer_fn, calibration, model, monitor, baseline_snap):
    regime_metrics = []
    for cfg in build_six_regime_configs():
        fam = cfg["name"]
        N = cfg["N"]
        samples = stream(cfg)
        early = release(rec, fam, "deadline4_valid", infer_fn, next(samples))
        final = release(rec, fam, "deadline6_valid", infer_fn, next(samples))
        truth = next(samples)
        samples.close()
        gc.collect()
        if early is None or final is None:
            for mkey in CEIL_REGIME:
                rec.record(fam, f"sla_{mkey}", False, "invalid infer output")
            continue
        P4, M4 = early
        P6, M6 = final

'''+s[b:]
s=s.replace('            if name == "edge_zero_rho_zero_adapt":\n                data["flip"][0] = 1.\n                data["flip"][1] = 0.\n','')
s=s.replace('    sigma = 1.55','    if depth == 0:\n        flip[0],flip[1] = 1.,0.\n    sigma = 1.55')
s=s.replace('            snapshot =','            del eps, innov, z_all, sig, rec\n            snapshot =')
s=s.replace('            yield snapshot','            yield snapshot\n            del snapshot')
s=s.replace('    elapsed = time.monotonic() - t0','    elapsed = time.monotonic() - t0\n    rec.record("pooled_sla_and_resources", "wall_time", elapsed <= 600., f"{elapsed:.3f} s")')
(task/'tests/verify.py').write_text(s)
(root/'dev/calibration/verify.py').write_text(s.replace('DRAW_SEED = 818231','DRAW_SEED = 9235741'))
