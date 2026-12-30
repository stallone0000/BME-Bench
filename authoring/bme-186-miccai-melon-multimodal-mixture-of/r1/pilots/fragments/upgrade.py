from pathlib import Path
id=Path(__file__).resolve().parents[1].name
original=Path('easy-pool')/(id+'__round-0')/'tests/verify_monitor.py'
p=Path('tasks')/id/'tests/verify_monitor.py'
s=original.read_text()
s=s.replace('930','930') # private shift seeds
s=s.replace('def generate_shift(','''def mechanical_path(S, R, gains, rng):
    # Each radio frame carries an independent sub-sample alignment error.
    n = len(R)
    delay = rng.integers(0,4,n//600) + rng.uniform(.10,.90,n//600)
    t = np.arange(n) - np.repeat(delay,600)
    aligned = np.column_stack([np.interp(t,np.arange(n+1)-1,np.r_[0.,r],left=0.) for r in R.T])
    force = np.einsum("ti,tij->tj",make_witness_channels(aligned),gains)

    # Integrate both mechanical memories before corrupting the receiver.
    m = signal.lfilter([.025],[1,-.975],S,axis=0,zi=.975*S[:1])[0]
    energy = ((S-m)**2).sum(axis=1)
    compression = signal.lfilter([.018],[1,-.982],energy/(energy+.038**2))
    normal = np.einsum("ij,ij->i",force,m)
    return (force + .65*normal[:,None]*m)*(1+.70*compression[:,None])


def generate_shift(''')
s=s.replace('        Z = make_witness_channels(R_b)\n','')
s=s.replace('pickup = np.einsum("tm,tmc->tc", Z, gains_t)','pickup = mechanical_path(S_b,R_b,gains_t,rng)')
s=s.replace('n_drops_lo=24','n_drops_lo=76').replace('n_drops_hi=36','n_drops_hi=99').replace('n_drops_lo=18','n_drops_lo=59').replace('n_drops_hi=28','n_drops_hi=84')
s=s.replace('cfg.get("n_drops_lo", 10)','cfg.get("n_drops_lo", 46)').replace('cfg.get("n_drops_hi", 20)','cfg.get("n_drops_hi", 68)')
s=s.replace('    S_p, R_p','    S_p, R_p').replace('seed=9199','seed=479007').replace('seed=seed, B=24','seed=seed+470000, B=24')
s=s.replace('    t_start = time.time()', '    torch.manual_seed(0)\n    np.random.seed(0)\n    t_start = time.time()')
s=s.replace('if np.max(mag) == 0.0','if np.ptp(vm) == 0.0')
s=s.replace('round(v, 7) for k, v','v for k, v').replace('round(mean_v, 7)','mean_v').replace('round(max_v, 7)','max_v')
s=s.replace('            if not ok_c:\n                all_regimes_executed', '            if cons_c is None:\n                all_regimes_executed')
s=s.replace('passed_r = len(indiv_failures) == 0','passed_r = ok_c and not indiv_failures').replace('"metrics": {k:', '"errors": errs_c,\n                    "metrics": {k:')
p.write_text(s)
