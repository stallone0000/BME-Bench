from pathlib import Path
p=Path('environment/worker.py')
s=p.read_text().replace('def run(c):','''def delivered(c,ids,w):
    # Independent reservoir of thermal energy on each possible execution.
    n,g = c['gates'].shape
    r = c['delay'].shape[1]
    j = np.arange(n)
    end = (c['origin'] + (c['gates'][j,ids//r%g] + c['delay'][j,ids%r])
           + c['dwell'])
    load = c['loss'][j,ids%r] * w
    beta = c['beta'][j,ids%r]
    result = np.zeros(c['live'].shape)
    for s,row in enumerate(c['live']):
        path = np.flatnonzero(row)
        e = end[path]
        dt = e[:,None] - e
        before = np.tril(np.exp(-np.maximum(dt,0.)/28000.),-1) @ load[path]
        result[s,path] = w[path]*np.exp(-beta[path]*before)
    return result


def run(c):''').replace('c["live"] * w, beams[:,ids]', 'delivered(c,ids,w), beams[:,ids]')
p.write_text(s)
p=Path('environment/smoke.py')
p.write_text(p.read_text().replace("if __name__", "case.update(beta=np.array([[0.1,0.2]]), fill=np.array([8]), capacity=np.array([8]))\nif __name__"))
p=Path('tests/hidden_cases.py')
s=p.read_text().replace('def _build_phantom(','''SEED_OFFSET = 0


def _supply(case, seed, scaled=False):
    rng = np.random.default_rng(81277 + seed)
    stage, live = case["stage"], case["live"]
    n, r = case["loss"].shape
    first = np.ones(n, dtype=bool)
    for row in live:
        path = np.flatnonzero(row)
        first[path[1:]] = np.diff(stage[path]) != 0
    # Filter cartridges differ by range, service bank and scan direction.
    factors = rng.uniform(.70, 1.30, r)
    slope = np.linspace(.74, 1.26, r)
    if seed % 2:
        slope = slope[::-1]
    bank = np.where(stage==0, .90, np.where(stage==1,1.22,.98))
    beta = .113 * bank[:,None] * factors * slope * rng.uniform(.85,1.15,(n,r))
    beta *= .113 / beta.mean()
    # Vary injections by branch. The buffer is shared across passes.
    amounts = np.array([15,12,11] if scaled else [39,34,31])
    fill = first * (amounts[stage] + rng.integers(-1,2,n))
    case.update(beta=beta,fill=fill,capacity=np.array([18 if scaled else 41]))
    ix = rng.permutation(len(live))
    for key in ("live","traces"):
        case[key] = case[key][ix]


def _build_phantom(''').replace('rng = np.random.default_rng(seed)\n','seed += SEED_OFFSET\n    rng = np.random.default_rng(seed)\n').replace('    seed: int,','    seed: int,\n    scaled: bool,').replace('    validate_case_schema(case, acceptance=True)','    _supply(case, seed, scaled)\n    validate_case_schema(case, acceptance=True)').replace('_build_phantom(**kw)','_build_phantom(scaled=False, **kw)').replace('seed=905,','seed=905, scaled=True,').replace('    validate_case_schema(case, acceptance=False)','    case.update(beta=case["loss"]*.13,fill=np.array([8,0,0]),capacity=np.array([8]))\n    validate_case_schema(case, acceptance=False)')
p.write_text(s)
p=Path('tests/physics_ref.py')
s=p.read_text().replace('"origin", "loss",','"origin", "loss", "beta", "fill", "capacity",').replace('    t_start = gates', '''    assert case["beta"].shape == (N,R) and np.all((0 <= case["beta"]) & (case["beta"]<=.35))
    assert case["capacity"].shape == (1,) and case["fill"].shape == (N,)
    for name in ("capacity","fill"):
        assert case[name].dtype.kind in "iu" and np.all(case[name] >= 0)
    assert np.all(case["fill"] <= case["capacity"])
    t_start = gates''',1)
s=s[:s.index('    sel_beams =',s.index('def replay_case'))]+'''    C = np.zeros((3,S,V))
    peak_heat = 0.
    violations = []
    terminal = []
    for s in range(S):
        last = heat = 0.
        charge = 0
        for i in np.flatnonzero(live[s]):
            g,r = divmod(int(ids_i[i]) % (G*R), R)
            end = float(origin[i]+(gates[i,g]+delay[i,r])+dwell[i])
            heat *= math.exp(-(end-last)/HEAT_TAU_MS)
            last = end
            fluence = float(w_f[i])*math.exp(-float(case["beta"][i,r])*heat)
            C[stage[i]:,s] += fluence*ref_beams_arr[s,ids_i[i]]
            heat += float(loss[i,r])*float(w_f[i])
            peak_heat = max(peak_heat,heat)
            charge += int(case["fill"][i])
            if charge > int(case["capacity"][0]):
                violations.append([s,int(i),"overflow",charge])
            charge -= int(8*w_f[i])
            if charge < 0:
                violations.append([s,int(i),"empty",charge])
        terminal.append(charge)
    charge_ok = not violations and not any(terminal)

'''+s[s.index('    t_mask = lab',s.index('def replay_case')):]
s=s[:s.index('    peak_heat = 0.0',s.index('def replay_case'))]+s[s.index('    reports = np.array',s.index('def replay_case')):]
s=s.replace('        "C2": C[2],','''        "C2": C[2],
        "charge_ok": charge_ok,
        "charge_terminal": terminal,
        "charge_violations": len(violations),''')
p.write_text(s)
p=Path('tests/verifier.py')
s=p.read_text().replace('Independent blind adversarial verifier for bme-167-physicsinmed-magnet-free-proton-th.', 'Offline controller and transport verification.').replace('np.einsum("si,siv->sv", case["live"] * w[None, :], ref_b[:, ids_i, :])','replay_case(case,ref_b,ids_i,w)["C2"]').replace('np.einsum("si,siv->sv", case["live"] * w[None, :], beams_scaled[:, ids, :])','replay_case(case,beams_scaled,ids,w)["C2"]').replace('ok_phys and rep["safety_ok"]','ok_phys and rep["charge_ok"] and rep["safety_ok"]').replace('                "target": rep["target"],','''                "policy_sha256": hashlib.sha256(ids.tobytes()+w.tobytes()).hexdigest(),
                "charge_ok": rep["charge_ok"],
                "charge_terminal": rep["charge_terminal"],
                "charge_violations": rep["charge_violations"],
                "target": rep["target"],''')
p.write_text(s)
