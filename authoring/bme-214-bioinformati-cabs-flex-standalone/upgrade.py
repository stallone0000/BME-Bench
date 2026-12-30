from pathlib import Path
import hashlib
t=Path('verify_suite.py')
s=t.read_text()
def sub(start,end,repl):
    global s
    i=s.index(start)
    s=s[:i]+repl+s[s.index(end,i):]
s=s.replace('557a9fe3a3fe02f03cfd1f667822871392370c9d9f8b7777ae5bb6577c7b3135',hashlib.sha256(Path('../environment/pipeline.py').read_bytes()).hexdigest())
s=s.replace('    "contact":','    "activity": 0.03,\n    "contact":',2)
s=s.replace('s * n * n + s * p','s * n * n + s * p + s - 1').replace('return ids_f, u, M, A, D, H','return ids_f, u, M, A, D, H, out[pos:]')
sub('REGIME_CONFIGS =','class VerifierReport', '''from phantoms import REGIMES, REPEATS, SEED, sample

REGIME_CONFIGS = [dict(name=f"R{i+1:02d}") for i in range(len(REGIMES))]


def generate_regime_trajectory(regime_idx, traj_idx):
    return tuple(sample(regime_idx, traj_idx, SEED).values())


def reference_collections(population, bias):
    # Propagate absolute masses, independently bisect in log activity.
    mass = population / population.sum()
    cuts, log_a = [], []
    for row, affinity in enumerate(np.vstack((bias, bias))):
        recovery = .35 if row < len(bias) else .48
        target = recovery * mass.sum()
        low, high = -40., 40.
        for _ in range(60):
            mid = (low + high) / 2
            z = math.exp(mid) * affinity
            captured = mass * z / (1. + z)
            if captured.sum() < target:
                low = mid
            else:
                high = mid
        cuts.append(captured / captured.sum())
        log_a.append(mid)
        mass = mass / (1. + z)
    return np.array(cuts + [mass/mass.sum()]), np.array(log_a)


''')
s=s.replace('D_ret, H_ret = unpack_pipeline_output(out, s,','D_ret, H_ret, dose = unpack_pipeline_output(out, 2*s+1,')
sub('    p_full = bias_copy','    M_arch,', '''    p_full, full_log = reference_collections(base_copy, bias_copy)
    q_arch, archive_log = reference_collections(u, bias_copy[:,ids])
    if np.max(np.abs(dose - archive_log)) > CONSISTENCY_TOL:
        return False, "archive log activity mismatch", None, None

''')
s=s.replace('    return True, "ok", (sq_pos, sq_exc, sq_cov, sq_con), out','''    sq_activity = float(np.mean((archive_log-full_log)**2))
    return True, "ok", (sq_pos, sq_exc, sq_cov, sq_con, sq_activity), out


def check_inventory(report, cid, family, out, coords, base, k):
    r, t = coords.shape[:2]
    totals = np.bincount(out[:k].astype(int)//t, weights=out[k:2*k], minlength=r)
    err = np.max(np.abs(totals - base.reshape(r,t).sum(1)))
    report.record(cid+"_inventory", family, err <= 1.e-9, f"max mass discrepancy {err:.4g}")
''')
s=s.replace('ok, detail, _, _ = run_single','ok, detail, _, output = run_single').replace('                    report.record(cid, "interface_edges_and_bounds", ok, detail)','''                    report.record(cid, "interface_edges_and_bounds", ok, detail)
                    if ok:
                        check_inventory(report, cid, "interface_edges_and_bounds", output, coords, base, k)''')
s=s.replace('                        sq_list.append(sq)','''                        check_inventory(report, cid, r_name, out, coords, base, k)
                        sq_list.append(sq)''')
s=s.replace('12 Hidden Regimes x 24 Trajectories = 288 trajectories','Quantitative suites').replace('range(24):','range(REPEATS):').replace('r_valid_count == 24','r_valid_count == REPEATS').replace('len(regime_scores) == 12','len(regime_scores) == len(REGIMES)').replace('/12 regimes completed all 24 valid','/{len(REGIMES)} regimes completed all {REPEATS} valid').replace('0, 3, 6, 8','0, 3, 6, 7').replace('"contact": float(rmse[3]),','"contact": float(rmse[3]),\n                        "activity": float(rmse[4]),').replace('"covariance", "contact"]','"covariance", "contact", "activity"]')
s=s.replace('            "pipeline.analyze": snapshot','            "pipeline.fractions": snapshot_code_obj(pipeline_mod.fractions),\n            "pipeline.analyze": snapshot')
sub('        p = quantitative["pooled"]','if __name__', '''        for key in ("pooled","worst","headroom_pct"):
            print(key, quantitative[key])


''')
t.write_text(s)
