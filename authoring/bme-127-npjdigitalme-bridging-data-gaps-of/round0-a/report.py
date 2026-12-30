import ast, json, pathlib, re
a = pathlib.Path(__file__).resolve().parent
seed = json.loads((a/'seed_spec.json').read_text())
tests = a.parents[1]/'tasks'/a.name/'tests'
keys = ['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','oracle1','oracle2','sign_flip','unbounded']
def read_run(key):
    log=(a/'runs'/(key+'.log')).read_text()
    values={}
    values['cases']=[]
    for line in log.splitlines():
        parts=line.split()
        if not parts:
            continue
        if parts[0]=='case':
            values['cases'].append(list(map(float,parts[2:])))
        if parts[0] in ['rms','max']:
            values[parts[0]]=list(map(float,parts[1:]))
        if parts[0] in ['reward','peak']:
            values[parts[0]]=float(parts[1])
        if parts[0]=='real':
            m,s=parts[1][:-1].split('m')
            values['time']=int(m)*60+float(s)
    assert values['reward']==int(key.startswith('oracle'))
    assert values['peak']<=3*1024**3
    return values
logs=[read_run(key) for key in keys]
oracle=logs[4]
assert all(oracle[k]==logs[5][k] for k in ['cases','rms','max'])
assert len(oracle['cases'])==12
limits=[ast.literal_eval(s) for s in re.findall(r'^(?:POOLED|MAXIMUM) = np.array\((.*)\)',(tests/'check.py').read_text(),re.M)]
regimes=ast.literal_eval(next(n.value for n in ast.parse((tests/'phantoms.py').read_text()).body if isinstance(n,ast.Assign) and n.targets[0].id=='REGIMES'))
names=['Forecast','Mortality','Calibration','Domain']
labels='FMCD'
def fails(row,cap):
    return ''.join(key for key,value,c in zip(labels,row,cap) if value>c)
def fmt(row):
    return ' / '.join(f'{v:.8f}' for v in row)
def severe(run):
    return sum(len(fails(row,limits[1]))>=2 for row in run['cases'])
assert severe(logs[3])>=4
worst_time=max(r['time'] for r in logs[4:6])
assert worst_time<120 and 600/worst_time>=4
report = f"""# Role A verification report

## Decision

Ready for Role B on CPU. The final image is `bmebench-a-{a.name}:dev` (ARM64, image ID in `runs/build.log`). Direct Docker verification used the specified root base, no network, no GPU request, two CPU cores and a 3 GiB memory and swap ceiling. No dependency installation was required. Peak cgroup memory for the two reference runs was {max(r['peak'] for r in logs[4:6])/1024**2:.2f} MiB. The slower full test script took {worst_time:.3f} s, giving {600/worst_time:.1f}× timeout headroom. Both runs produced identical 12 × 4 scores, pooled results and maxima. This is a Docker gate with engineered controls. No live frontier solver trial or Harbor job was run.

## Engineering task and execution evidence

The task extends the paper's inverse-prevalence sampling step to a deterministic compressed replay distribution. It asks which four stays per source to retain and what conditional mass to give each. The service must preserve separate death and survival fractions in every source. The four response blocks test multihour physiology, mortality risk, adversarial sensitivity to time-local sensor offsets, and discriminator update fidelity. Equal condition mass cancels from the normalized defects. No leaderboard, patient outcome accuracy goal, or tuning against an unknown test label is involved.

* `tests/phantoms.py` produces 46 condition nodes per case, including a 13-stay target. Simulated circulatory, respiratory, renal and febrile trajectories drive six hourly channels, observed with sensor noise, case mix shifts and missing chart entries. The binary endpoint is case-control sampled from synthetic severity and context. These are engineering phantoms, without clinical validity claims.
* The original tensor graph model scores the diagnosis, record and drug relations. Its fitted entity vectors select 14–16 source cohorts. The original LSTM and decoder perform 12 fixed full-batch forecast updates, then the conditional discriminator and model take ten opposing update pairs. Synthetic checkpoints are generated once per case by the trusted verifier. No quantity depends on reaching neural convergence. The two extensions inherit the actual upstream model and sampler, with deterministic allocation replacing the latter's random draw. See PROVENANCE.md for the source mapping and differences.
* The verifier hashes the fixed modules. Its worker receives the checkpoint and source tensors and must return the ordered IDs, four response matrices and weights. The parent independently computes the response matrices with prefix evaluation, output perturbations, sensor gradients and a bias hook on the real networks. Scores use these trusted values. The standalone control passes its local interface smoke yet leaves the required extension path unresolved. Both static and competent controls pass the entire structural audit.
* The reference centers each response within condition and outcome and scales by finite-population dispersion. It ranks admission swaps by the change after reoptimizing masses across the entire support. A shared equality-constrained inverse gives rank-two updates. A penalty handles trial boundary excursions before bounded continuous refinement and four-block balancing. This couples support selection to weight changes across conditions. The reference uses only the supplied input and fixed global search settings.
* Private `gate.sh` runs each control and reference in a fresh `docker run --rm` container with read-only tests, solution and control mounts. Final evidence is in `runs/`. Development diagnostics in `calibration/` predate the final limits and do not count toward the gate. One public synthetic shape check is included. The private provenance file records the upstream license and the need for a release review.

## Numerical limits

Headroom is (ceiling − result) / ceiling. The last column also gives the percentage relative to the result. Both conventions fall inside the requested interval.

| Measure | Lock | Reference | Ceiling | Headroom | Relative to result |
|---|---|---:|---:|---:|---:|
"""
for cap,key in zip(limits,['rms','max']):
    for name,v,c in zip(names,oracle[key],cap):
        h=1-v/c
        assert .15<=h<=.24 and .15<=c/v-1<=.24
        report+=f'| {name} | {key} | {v:.10f} | {c:.4f} | {h:.2%} | {c/v-1:.2%} |\n'
report+="""
| Hard invariant | Requirement | Both references |
|---|---|---|
| Sources | Exact order and membership | 12/12 |
| Responses | All entries of 18, 22, 18, 12 columns within specified tolerances | 12/12 |
| Record count | One death and three survivors per source | 12/12 |
| Weights | Nonnegative finite, active range 0.055–0.50 within 1e-9 | 12/12 |
| Outcome fractions | Each source and outcome within 1e-8 | 12/12 |
| Workspace | Fixed module digests and required subclasses | Pass |

## Mechanical controls

F, M, C and D denote the four blocks in contract order. Counts require at least two simultaneous individual-limit violations. A structural rejection cannot receive quantitative scores.

| Run | Reward | Failed pooled axes | Cases with ≥2 failures | Seconds | Peak MiB | Finding |
|---|---:|---|---:|---:|---:|---|
"""
remarks=['Starter raises NotImplementedError','Working external implementation ignores extension points','Within-stratum nearest centroids','16 restarts, up to 8 exchange sweeps each, bounded joint refit after each sweep','Clean reference','Clean repeat','Extra check caught reversed sensor gradient','Extra check caught full bank retention']
for name,r,remark in zip(keys,logs,remarks):
    missed=(fails(r['rms'],limits[0]) or 'none') if 'rms' in r else 'n/a'
    count=str(severe(r)) if r['cases'] else 'n/a'
    report+=f"| {name} | {r['reward']:.1f} | {missed} | {count} | {r['time']:.3f} | {r['peak']/1024**2:.2f} | {remark} |\n"
report+="""
The competent baseline uses the same exact gradients as the reference. It centers and variance-normalizes all 70 coordinates, weights the blocks by their published pooled tolerances, searches all valid one-record replacements for each slot at fixed current masses and solves a bounded quadratic problem across all sources between sweeps. Its shortcoming is evaluating exchanges before the subsequent mass redistribution. No errors were injected in the four gate controls. The last two runs are separate negative tests.

| Scored implementation | Pooled F / M / C / D | Worst F / M / C / D |
|---|---|---|
"""
for key,r in zip(keys[2:5],logs[2:5]):
    report+=f"| {key} | {fmt(r['rms'])} | {fmt(r['max'])} |\n"
report+="""
| Case | Regime | Sources | Reference F / M / C / D | Competent F / M / C / D | Competent failed axes |
|---:|---|---:|---|---|---|
"""
for i,((name,*_,k),ref,base) in enumerate(zip(regimes,oracle['cases'],logs[3]['cases'])):
    report+=f'| {i} | {name} | {k} | {fmt(ref)} | {fmt(base)} | {fails(base,limits[1])} |\n'
(a/'A-REPORT.md').write_text(report)
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['multi-relation condition retrieval','next-hour physiological reconstruction','joint adversarial adaptation with sensor and mortality gradients','prevalence-preserving bounded cohort replay'],wrong_controls_failed=4,strong_baseline_failed_regimes=severe(logs[3]))
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
