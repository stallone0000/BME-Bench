"""Recheck the locked task, winner replay, every Docker run and the public ceilings."""
import ast,hashlib,json,sys,tomllib
from pathlib import Path

a=Path(__file__).resolve().parent
root=a.parents[1]
t=root/'tasks'/a.name
logs=a/'logs/r2'
seed=int((a/'validation-seed-r2').read_text())
archive=root/'synth/harbor-jobs/bme-sol-bme-194-scienceadvan-ai--r1-a1-1798623239'
controls=['r1_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
runs=['final-dev','final-fresh','repeat-dev','repeat-fresh']
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def load(name):
    folder=logs/name
    res=json.loads((folder/'results.json').read_text())
    assert res['reward']==float((folder/'reward.txt').read_text())
    assert 'verifier_internal' not in res['families']
    assert all(c['passed'] for c in res['cases'])==bool(res['reward'])
    return res
def wall(name):
    folder=logs/name
    return int((folder/'end').read_text())-int((folder/'start').read_text())
def rows(res):
    return [res['metrics']['pooled'],*res['metrics']['regimes'].values()]
def hashes():
    assert (a/'frozen-r2.sha256').read_text()==''.join(digest(p)+'  '+str(p.relative_to(t))+'\n' for p in sorted(t.rglob('*')) if p.is_file())
    assert (a/'frozen-r2.sha256').stat().st_mtime_ns < (a/'validation-seed-r2').stat().st_mtime_ns
    pub=(a/'PUBLIC-HANDOFF.md').read_text()
    for p in t.rglob('*'):
        if p.is_file() and p.relative_to(t).parts[0] in ['instruction.md','environment','task.toml']:
            assert digest(p)+'  '+str(p.relative_to(t)) in pub
hashes()
spec=(t/'environment/CONTRACT.md').read_text()
public={}
for line in spec.split('| Error |')[1].splitlines()[2:]:
    m,*vals=line.strip('|').split('|')
    public[m.strip()]=list(map(float,vals))
const={x.targets[0].id:ast.literal_eval(x.value) for x in ast.parse((t/'tests/grade.py').read_text()).body if isinstance(x,ast.Assign) and isinstance(x.targets[0],ast.Name) and x.targets[0].id in ['LIMITS_POOLED','LIMITS_LOCAL','BASE_SEED','FULL_TIMEOUT_SEC','REV_TIMEOUT_SEC','PAIRS_PER_REGIME']}
limits=[const['LIMITS_POOLED'],*const['LIMITS_LOCAL']]
assert limits==json.loads((a/'ceilings.json').read_text())
assert len(public)==6 and len(limits)==5 and const['PAIRS_PER_REGIME']==24
assert const['BASE_SEED']==28017071 and seed>=100000000
for m in public:
    assert [row[m] for row in limits]==public[m]
    assert public[m][0]<sum(public[m][1:])/4
def headrooms(res):
    return [100*(1-row[m]/limit[m]) for row,limit in zip(rows(res),limits) for m in public]
def ratio(name,res):
    r=res['runtime']
    return min(tomllib.loads((t/'task.toml').read_text())['verifier']['timeout_sec']/(wall(name)+1),
        const['FULL_TIMEOUT_SEC']/r['full_run']['elapsed_sec'],const['REV_TIMEOUT_SEC']/r['rev_run']['elapsed_sec'])
for name in runs+['final-'+m for m in controls]:
    if not (logs/name/'end').exists(): continue
    r=load(name)
    print(name,r['counts'],r['reward'],wall(name),r['metrics']['pooled'])
    if name in runs:
        hr=headrooms(r)
        print('margins',min(hr),max(hr),'runtime',ratio(name,r))
        for i in range(5):
            print(' '.join(f'{v:.2f}' for v in hr[i*6:i*6+6]))
if '--inspect' in sys.argv: sys.exit()
original=json.loads(next(archive.glob('*/verifier/results.json')).read_text())
replay=load('replay-original')
assert replay['reward']==original['reward']==1.0 and replay['metrics']==original['metrics']
assert len(replay['metrics']['regimes'])==6
for name in ['final-bypass_check','final-probe']:
    assert (logs/name/'end').exists()
assert (logs/'final-bypass_check/output').read_text().count(' ok ')==4
probe=(logs/'final-probe/output').read_text().splitlines()
assert probe.count('Interface OK')==2
gchecks=[abs(float(l.split()[-1])) for l in probe if l.startswith(('joint','adjoint'))]
costs=[float(l.split()[-1]) for l in probe if 'relative cost error' in l]
assert len(gchecks)==24 and len(costs)==4 and max(gchecks)<1e-6 and max(costs)<1e-12
sol={name:load(name) for name in runs}
bad={name:load('final-'+name) for name in controls}
for name,r in sol.items():
    assert r['reward']==1 and r['counts']=={'total':50,'pass':50,'fail':0}
    assert r['metrics']==sol[name.replace('repeat','final')]['metrics']
    assert next(c for c in r['cases'] if c['family']=='invariance_and_determinism')['value']==0
    assert len(headrooms(r))==30
    assert 15<=min(headrooms(r))<=max(headrooms(r))<=24
    assert ratio(name,r)>=4
for name,r in bad.items():
    assert r['reward']==0
    if name in controls[:3]:
        assert len(rows(r))==5
        assert all(v['fail']==0 for k,v in r['families'].items() if not k.startswith(('regime_','pooled')))
        assert all(any(row[m]>lim[m] for m in public) for row,lim in zip(rows(r),limits))
    else:
        assert r['families']['integrity']['fail']==2
assert all(c['limit']==limits[i][m] for i,group in enumerate(['pooled_sla',*sol['final-dev']['metrics']['regimes']])
           for m in public for c in sol['final-dev']['cases'] if c['family']==group and c['name'].startswith(m+'_'))
assert bad['r1_winner']['families']['pooled_sla']['fail']==6
assert (logs/'prebalance/final-fresh/results.json').is_file()
for n in ['dev','fresh']:
    assert sol['final-'+n]['runtime']['output_sha256']==sol['repeat-'+n]['runtime']['output_sha256']
assert sol['final-dev']['runtime']['output_sha256']!=sol['final-fresh']['runtime']['output_sha256']
hr=[x for r in sol.values() for x in headrooms(r)]
slow=min(ratio(n,r) for n,r in sol.items())
recon=digest(a/'a-controls/r1_winner/reconstruction.py')
assert recon=='32b1b2af9ab0d08e57a3e4c67cb1f010f9228b42f596a118e802e3ab3230de94'
assert digest(a/'a-controls/r1_winner/DataPath.py')=='37df27b4f9601f95151b69ea7741f6fd1eb545e8687263a15dd4efde917e311d'
assert digest(a/'a-controls/r1_winner/run_parameter_images.py')=='a2fe03b3de8a7010467f78db608e3f9b40c50bcaa4490e344f97df3038a06a63'
report=(a/'r2-report-head.md').read_text()
report+=f"""
## Validation protocol

The build used linux/arm64 and tag bmebench-a-{a.name}:r2. run_r2.sh starts disposable offline containers with two CPUs, four thread environment limits of 2, 4 GiB memory and read-only mounts for the implementation and tests. The reference also limits its small BLAS operations to one worker. The verifier uses a separate 3 GiB peak RSS gate on the driver. The driver and two-sample repeat run have 960 s and 90 s. The verifier has 1440 s. These budgets account for 96 larger coupled fits and 192 truth/estimate encoder batches per suite.

All paths below are relative to this authoring folder. logs/r2/ holds raw JSON, reward files and timing records. replay-original/ passed 60/60 and reproduced 42/42 unrounded Harbor metrics exactly. The recovered reconstruction.py has SHA-256 `{recon}`. final-probe/output gives maximum relative loss error {max(costs):.2g} and maximum directional derivative error {max(gchecks):.3g}. final-bypass_check/output records the four valid direct runs.

pilot-dev and pilot-cal used master seeds 28017071 and 31507371, with provisional thresholds. calibrate_r2.py used their means for the first pass. The first holdout (487364759) passed, but its local exchange headroom ranged from 9.91% to 24.78%. That holdout became a third calibration set. One early two-stage variant that froze only registration failed just the motion regime on the pilot. It is preserved in prebalance/strong_competent_baseline. The final staged baseline has independent estimators for both the geometry and the return filter.

The first frozen version and its runs are recorded under prebalance/ and logs/r2/prebalance/. I stopped two superseded repetitions and a superseded winner run. Their partial logs do not count as verification. The final design controls sampling variability by drawing one independent pair in each cell of a 4 by 6 grid of dose exponent and filter phase in every regime. The same ranges are retained with independent variation inside each cell. balance_r2.py sets limits from all three pilot means, targeting 18.7% pooled and 19.8% local. The verifier and driver budgets include allowance for shared-host load, which approached the original fourfold margin. The repeat probe duration, number of CPUs and memory budgets were held fixed.

freeze_r2.py fixed all task bytes in frozen-r2.sha256 before drawing fresh master {seed}. In the validation copy only BASE_SEED changed. Every individual pair uses master + 1000 × zero-based regime + pair index. Acquisition, anatomy, calibration and noise are regenerated. No limits depend on the running solver. Role B still needs to independently verify the upgraded task.

## Results

Every oracle run passed 50/50. Each repeat ran in a new container. Complete output digests and all full-precision metrics matched exactly. Reversed and renamed output discrepancies were zero. The wall column includes container startup, installation, generation, driver, reversed probe, scoring and teardown. The runtime factor takes the smallest budget ratio across the two driver runs and total wall time, adding one second to the latter for timestamp rounding.

| Run | Reward | Wall s | Driver s | Reverse s | Scoring s | Max driver MiB | Min factor |
|---|---:|---:|---:|---:|---:|---:|---:|
"""
for n,r in sol.items():
    rt=r['runtime']
    f,b=rt['full_run'],rt['rev_run']
    report+=f"| {n} | 1.0 | {wall(n)} | {f['elapsed_sec']} | {b['elapsed_sec']} | {rt['scoring_sec']} | {max(f['peak_rss_mib'],b['peak_rss_mib'])} | {ratio(n,r):.3f}× |\n"
report+="""
The margin is 100 × (1 − error / ceiling), computed on unrounded values. Every row is mandatory.

| Group | Error | Ceiling | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|
"""
for name,lim,dev,fresh in zip(['Pooled','Turnaround','Motion','Chromatic','Monitor/readout'],limits,rows(sol['final-dev']),rows(sol['final-fresh'])):
    for m in public:
        report+=f"| {name} | {m} | {lim[m]:.6f} | {dev[m]:.8f} | {100*(1-dev[m]/lim[m]):.2f}% | {fresh[m]:.8f} | {100*(1-fresh[m]/lim[m]):.2f}% |\n"
report+="""
## Control discrimination

The four counts give failed local metrics out of six in contract order. The first three controls passed every non-accuracy check. The last two were rejected by both AST checks before driver execution.

| Control | Reward | Passed | Local misses | Gain | Spectrum | Oxygen | Exchange | Detail | Response |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
"""
for n,r in bad.items():
    fail=[str(v['fail']) for k,v in r['families'].items() if k.startswith('regime_')]
    metrics=[f'{v:.7f}' for v in r['metrics']['pooled'].values()]
    report+=f"| {n} | 0.0 | {r['counts']['pass']}/{r['counts']['total']} | {' / '.join(fail) or 'N/A'} | "+' | '.join(metrics or ['—']*6)+' |\n'
report+=f"""
## Reproduction

From the benchmark root, set `a=authoring/{a.name}` and `t=tasks/{a.name}`. Build with `docker build -t bmebench-a-{a.name}:r2 "$t/environment"`. Use a unique log directory name for each run. The commands below use the same read-only solution and test mounts as the recorded runs.

```bash
bash "$a/run_r2.sh" oracle check-dev
bash "$a/run_r2.sh" oracle check-fresh {seed}
bash "$a/run_r2.sh" r1_winner check-original original
for method in r1_winner strong_competent_baseline decoupled_or_static standalone_bypass nop
do
    bash "$a/run_r2.sh" "$method" "check-$method"
done
docker rmi -f bmebench-a-{a.name}:r2 || true
```

The expected complete output digests for the two oracle suites are `{sol['final-dev']['runtime']['output_sha256']}` and `{sol['final-fresh']['runtime']['output_sha256']}` in that order. Results are in each run's results.json. The original comparison uses the archived tests. The frozen public source differs only inside the editable method body and in the smoke and contract relative to the original replay image.

## Handoff

The 30 ceilings had {min(hr):.2f}% to {max(hr):.2f}% headroom across both suites. The minimum observed runtime factor was {slow:.3f}×. These are measured results on this host and the stated seeds. audit_r2.py checked the full task including raw model bytes and wrote PUBLIC-HANDOFF.md with the 12 public hashes. certify_r2.py checks these hashes, public/verifier threshold agreement, replay equality, probe results, control failures and repeatability before writing the status.
"""
status=json.loads((a/'round1/A-STATUS.json').read_text())
for k in ['r0_replay_reward','r0_winner_reward']: status.pop(k,None)
status.update(status='ready_for_b',round=2,regimes=4,pairs=96,
    real_system_mechanisms=['split-arm hyperspectral calibration and deforming return geometry',
    'filter drift and biased monitor fusion','persistent charge and saturable cross-band delayed light',
    'dose-dependent deoxygenation with conserved total haemoglobin','frozen masked spectral encoder response'],
    strong_baseline_failed_regimes=4,r1_replay_reward=1.,r1_winner_reward=0.,r1_winner_sha256=recon,
    oracle_rewards={n:r['reward'] for n,r in sol.items()},control_rewards={n:r['reward'] for n,r in bad.items()},
    oracle_headroom_percent=[round(min(hr),4),round(max(hr),4)],minimum_runtime_margin=round(slow,4),
    validation_seed=seed,development_seed=const['BASE_SEED'],evidence='logs/r2/',manifest='frozen-r2.sha256')
(a/'A-REPORT.md').write_text(report)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
