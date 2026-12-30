from summarize import *
import hashlib
n=sys.argv[1]
jobs=dict(dev='Oracle development',devrepeat='Oracle development repeat',fresh='Oracle validation',freshrepeat='Oracle validation repeat',
          winner='r1_winner', strong='strong_competent_baseline',strongfresh='Same baseline on validation',
          static='decoupled_or_static',bypass='standalone_bypass',nop='nop',short='r2_short',cold='r2_cold')
data={k:check(k+n) for k in jobs}
for k in ('dev','fresh'):
    assert (Path(k+n)/'results.json').read_bytes()==(Path(k+'repeat'+n)/'results.json').read_bytes()
    assert data[k]['reward']==1
    assert all(.15<=m<=.24 for m in data[k]['margins']),k
assert len(data['strong']['failed_regimes'])>=4
controls={jobs[k]:data[k]['reward'] for k in ('winner','strong','static','bypass','nop','short','cold')}
assert not any(controls.values())
assert not data['strongfresh']['reward']
assert all(result['counts']['total']==16 for result in data.values())
assert 'All scores' in Path('check'+n+'.log').read_text()
assert Path('original.json').read_bytes()==Path('replay1/results.json').read_bytes().rstrip()
slow=max(v['seconds'] for k,v in data.items() if k.startswith(('dev','fresh')))
assert 560/slow>=4
def result(name):
    return json.loads((Path(name+n)/'results.json').read_text())['cases']
assert result('winner')[0]['pass'] and len(data['winner']['failed_cases'])==14
assert result('strong')[0]['pass'] and all(c.get('overtravel',0)<=1e-7 for c in result('strong'))
assert all(c['tracking']>.475 and c['max_tip']>1.06 for c in result('winner')[1:-1])
assert (Path('nop'+n)/'results.json').read_bytes()==(Path('bypass'+n)/'results.json').read_bytes()
seed=int(Path('validation'+n+'.seed').read_text())
dev=int(re.search('^SEED = (.+)',(t/'tests/plant.py').read_text(),re.M)[1])
margins=data['dev']['margins']+data['fresh']['margins']
status=json.loads(Path('old_baseline/A-STATUS.json').read_text())
status.pop('r0_winner_reward')
status.update(round=2,real_system_mechanisms=[
    'Loaded three-section boundary solves with exported prior and servo in the loop',
    'Delayed command admission, spool lag, cable play and inter-section guide displacement',
    'Two moving viscoelastic sleeves with relaxing offsets and irreversible work',
    'Coupled heat reservoirs and temperatures with exposure-dependent take-up and clearance loss',
    'Causal partial sensing and independent post-actuation tracking and pointing checks'],
    oracle_guard_seconds=560,task_timeout_seconds=600,scored_ticks=874,approach_ticks=252,
    development_cases_passed=data['dev']['counts']['pass'],validation_cases_passed=data['fresh']['counts']['pass'],
    r1_winner_failed_physical_runs=len(data['winner']['failed_cases']),
    strong_baseline_validation_failed_regimes=len(data['strongfresh']['failed_regimes']),
    wrong_controls_failed=len(controls),control_rewards=controls,r1_winner_reward=data['winner']['reward'],
    strong_baseline_failed_regimes=len(data['strong']['failed_regimes']),
    strong_baseline_failed_runs=len(data['strong']['failed_cases']),
    strong_baseline_multi_axis_regimes=len({name.split('/')[0] for name,v in data['strong']['failed_cases'].items() if len(v)>1}),
    development_seed=dev,validation_seed=seed,oracle_dev_reward=data['dev']['reward'],oracle_validation_reward=data['fresh']['reward'],
    margin_min=min(margins),margin_max=max(margins),guard_headroom=560/slow,oracle_max_seconds=slow,
    oracle_runs=4,held_out_runs=7,fixed_regression_runs=[0,1,7,9,11,12,13],oracle_deterministic=True,
    evidence='A-REPORT.md',freeze='r2/freeze'+n+'.sha256',image=Path('build'+n+'.log').read_text().splitlines()[-1])
status['status']='ready_for_b'
Path('evidence.json').write_text(json.dumps(dict(labels=labels,limits=limits,runs=data),indent=2)+'\n')
def row(*args):
    return '| '+' | '.join(map(str,args))+' |\n'
md=Path('report.md').read_text()
md+=f"""
## Docker qualification

The tag was `bmebench-a-{a.name}:r2`. Image `{status['image']}`. Every run used automatic removal, two CPUs, no network and a 3 GiB memory and swap cap. Elapsed seconds include solution installation, smoke, rig rebuild and verification. The slowest oracle took {slow:.3f} s, leaving {560/slow:.2f}× against the 560 s alarm and {600/slow:.2f}× against the 600 s task timeout. Peak memory is container cgroup memory. Each pair of oracle results matched byte for byte. The tag was removed after verification. See r2/cleanup.log. The development root was {dev}. Validation root {seed} was drawn after `r2/freeze{n}.sha256`. Only the isolated copy of the generator's SEED assignment changes for validation.

| Run | Passed / 16 | Failed physical families / 6 | Reward | Seconds | MiB | Directory under r2 |
|---|---:|---:|---:|---:|---:|---|
"""
for k,title in jobs.items():
    v=data[k]
    md+=row(title,v['counts']['pass'],len(v['failed_regimes']),v['reward'],f"{v['seconds']:.3f}",f"{v['peak']/1048576:.1f}",k+n)
md+=f"""
All 14 winner runs completed through the firmware path. Its pooled tip RMS rose from 0.256494 mm to {data['winner']['values'][1]:.6f} mm. Even the smallest run RMS was {min(c['tracking'] for c in result('winner')[1:-1]):.6f} mm. All 14 exceeded both the old 0.475 mm per-run tracking limit and the old 1.06 mm instantaneous tip ceiling. The new displacement and jerk checks are unnecessary to establish that failure. Continued simulation after a safety breach is diagnostic only.

The independent baseline failed {len(data['strong']['failed_cases'])} runs across {len(data['strong']['failed_regimes'])} physical regimes. It passed integration and all actuator checks. The table lists the actual failed checks for each submission at the development root. The static alternative and the starter also completed the physical tests. The bypass produced the same results as nop.

| Case | Round 1 winner | Independent baseline |
|---|---|---|
"""
for c in result('winner')[1:]:
    def bad(k):
        if c['name']=='pooled':return ', '.join(fields[i] for i,v in enumerate(data[k]['values'][:6]) if v>pool[i]) or 'pass'
        return ', '.join(data[k]['failed_cases'].get(c['name'],['pass']))
    md+=row(c['name'],bad('winner'),bad('strong'))
md+=f"""
## Mechanism checks

With the short plan, one committed pose leaves only two controllable intervals. The resulting jerk RMS was {data['short']['values'][3]:.6f} against {pool[3]}. Removing heat feedback while keeping geometric clearance checks raised pooled reconstruction error to {data['cold']['values'][0]:.6f} mm against {pool[0]} mm. The reference used the same firmware path and scored {data['dev']['values'][3]:.6f} jerk and {data['dev']['values'][0]:.6f} mm reconstruction error. These ablations test the stated implementations only. Other causal controllers may pass.

## Continuous headroom

The upper-bound reserve is 100 × (1 − value / limit). The clearance reserve is 100 × (value / floor − 1). A per-run limit is reported against the maximum over all 14 runs. Safety peaks cover approach and scored ticks except for scored-only tip error. Actuator ratios use the installed bounds before numerical tolerance. Margins use unrounded data. The timing guard and memory budget are checked separately.

| Measure | Bound | Dev | Validation | Dev reserve | Validation reserve |
|---|---:|---:|---:|---:|---:|
"""
for i,label in enumerate(labels):
    md+=row(label,limits[i],*[f"{data[k]['values'][i]:.7f}" for k in ('dev','fresh')],*[f"{100*data[k]['margins'][i]:.3f}%" for k in ('dev','fresh')])
md+=f"""
## Reproduction

Run `bash authoring/{a.name}/rerun2.sh` from the benchmark root. It checks the task and control hashes, rebuilds the image, runs an independent transition audit and compares fresh Docker results with the archived qualification. For a separate Round 1 Docker replay run `bash r2/replay1.sh` in the authoring directory. Run `python3 r2/restore.py` in the authoring directory to verify the three recovered sources against the recorded edits and check the old replay. The complete results, exit rewards, timings, input hashes and build log are in r2. `r2/evidence.json` contains unrounded measurements, margins and failed checks. `r2/check{n}.log` records the independent simulation and seed comparison. The reports and freeze from the prior B pass describe Round 1 only.
"""
(a/'A-REPORT.md').write_text(md)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
Path('final').write_text(n+'\n')
print(json.dumps(status,indent=2))
