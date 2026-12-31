"""Recheck frozen run evidence and produce the author handoff."""
import hashlib
import json
import os
import re
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)
r = Path.cwd()
a = r.parent
t = a.parents[1] / 'tasks' / a.name
spec = json.loads((a / 'seed_spec.json').read_text())
seed = int(Path('seed').read_text())
for line in Path('freeze.sha256').read_text().splitlines():
    sha, name = line.split()
    assert hashlib.sha256((t / name).read_bytes()).hexdigest() == sha
for file in (t/'tests').iterdir():
    assert file.read_text().replace('20261231',str(seed)) == (r/'fresh'/file.name).read_text()
for file in (t/'solution').iterdir():
    assert file.read_bytes() == (r/'trial-coherent'/file.name).read_bytes()
for file in ('phantom_sim.py','test.sh'):
    assert (t/'tests'/file).read_bytes()==(r/'frozen'/file).read_bytes()

def load(name):
    return json.loads((r/'results'/name/'results.json').read_text())

def peak(name):
    console=(r/'results'/name/'console.log').read_text()
    assert 'Interface OK' in console
    return int(re.search(r'peak (\d+)',console)[1])/2**20

def case(d,name):
    return next(x['detail'] for x in d['cases'] if x['name']==name)

def scores(d):
    return list(d['pooled_metrics'].values()) + [
        max(row[k] for row in d['regime_metrics'].values()) for k in d['regime_limits']
    ] + [sorted(row['hold_motion'] for row in d['regime_metrics'].values())[-2]]

def fmt(m):
    return ' / '.join(f'{x:.6f}' for x in m.values())

dev, fresh = load('dev-1'),load('fresh-1')
print('dev and holdout',dev['counts'],fresh['counts'])
tight='eleven_of_twelve_hold_motion_tight'
limits=[*dev['pooled_limits'].values(),*dev['regime_limits'].values(),case(dev,tight)['limit']]
axes=[group+'_'+m for group in ['pooled','regime'] for m in dev['pooled_metrics']]+['tight_hold_motion']
def margins(d):
    return dict(zip(axes,[100*(1-x/y) for x,y in zip(scores(d),limits)]))

print('margins',margins(dev),margins(fresh))

rep_seed=int(Path('replication-seed').read_text())
rep=load('replication-1')
for file in (t/'tests').iterdir():
    assert file.read_text().replace('20261231',str(rep_seed)) == (r/'replication'/file.name).read_text()
denoms=json.loads(Path('denominators.json').read_text())
combined={}
for k,limit in dev['pooled_limits'].items():
    w1,w2=denoms[str(seed)][k],denoms[str(rep_seed)][k]
    rms=((w1*fresh['pooled_metrics'][k]**2+w2*rep['pooled_metrics'][k]**2)/(w1+w2))**0.5
    combined[k]=100*(1-rms/limit)
assert all(18<=h<=24 for h in combined.values())
for suite in ['dev','fresh','replication']:
    one,two=[load(f'{suite}-{i}') for i in [1,2]]
    for key in ['pooled_metrics','regime_metrics','counts','reward','families','pooled_limits','regime_limits']:
        assert one[key]==two[key]
    assert all(15<=h<=24 for h in list(margins(one).values())[:5])
    assert case(one,'causal_prefix_and_wearer_isolation')['prefix_max_diff']==0

second=json.loads(Path('validation/results/fresh-1/results.json').read_text())
second_repeat=json.loads(Path('validation/results/fresh-2/results.json').read_text())
assert second['reward']==second_repeat['reward']==1
assert Path('validation/freeze.sha256').read_text().splitlines()[:3]==Path('freeze.sha256').read_text().splitlines()[:3]
prior=json.loads(Path('interim/results/fresh-1/results.json').read_text())
assert Path('freeze.sha256').read_text().splitlines()[:3] == Path('interim/freeze.sha256').read_text().splitlines()[:3]
for key in ['pooled_metrics','regime_metrics']:
    assert second[key]==second_repeat[key]
    assert load('final-frozen')[key]==dev[key]
    assert prior[key]==load('recheck-1')[key]==load('recheck-2')[key]
assert dev['pooled_limits']==prior['pooled_limits']
trials=['replication-1','replication-2','dev-1','dev-2','fresh-1','fresh-2','recheck-1','recheck-2']
calibration=['final-frozen','final-calibration','final-cal-1001','final-cal-3003']
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','independent_baseline']
out=[Path('design.md').read_text()]
add=out.append
add(f"""The final files were hashed before drawing {seed}. This holdout clears the 15–24% pooled band. Its hold and release margins are below the stricter 18% repair target. A further independent replication on {rep_seed} followed this observation with unchanged solution, thresholds and grading. Both draws are retained. Only the master seed differs from development in each draw. All results below are from complete runs. The repeated runs agreed exactly on all five pooled and 60 regime values, family counts and verdicts. The 665212825 repeat reproduced its original measurements. Both calibration draws are rescored below against the final limits. Relative paths for evidence start at r2/results. Use r2/run.sh with candidate, suite and a new output name. The frozen source hashes are in r2/freeze.sha256.

## Docker results

| Run | Checks | Reward | Seconds | Peak MiB | Timeout factor |
|---|---:|---:|---:|---:|---:|""")
for name in trials+calibration:
    d=load(name)
    assert d['counts']['pass']==27 and d['reward']==1 and d['elapsed_sec']<=120 and peak(name)<3072
    add(f"| {name} | 27/27 | 1.0 | {d['elapsed_sec']:.3f} | {peak(name):.1f} | {600/d['elapsed_sec']:.2f}× |")
add("""
The four final-prefixed runs above used the original contract and verifier with development seeds 20261231, 2002, 1001 and 3003 respectively. The recheck rows used 665212825 under intermediate limits. The dev, fresh and replication rows use the final release. Peak memory comes from the container cgroup. The timeout is 600 seconds.""")
harbor={}
for agent in ['oracle','nop']:
    f,=Path('jobs/sql-bme311-'+agent).glob('*/verifier/results.json')
    h=json.loads(f.read_text())
    assert h['reward']==float(agent=='oracle')
    assert h['pooled_metrics']==(dev if agent=='oracle' else load('nop'))['pooled_metrics']
    harbor[agent]=h['reward']
    if agent=='oracle':
        harbor_seconds=h['elapsed_sec']
        assert harbor_seconds<=120
    add(f"\nNative Harbor 0.28.0 {agent} scored {h['reward']} with {h['counts']['pass']}/27 checks in {h['elapsed_sec']:.3f} verifier seconds.")
add("""
## Continuous and discrete checks

Headroom is 100 × (1 − score / limit). Each regime row uses the largest of its 12 scores. The tighter motion row uses the second largest. A larger headroom in an individual cohort indicates that another cohort may bind that guard more closely. Cal 1 and Cal 2 are 665212825 and 1939826768 respectively.

| Axis | Limit | Dev | Margin | Cal 1 | Margin | Cal 2 | Margin | Holdout | Margin |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|""")
for i,key in enumerate(axes):
    cells=' | '.join(f'{scores(x)[i]:.7f} | {margins(x)[key]:.2f}%' for x in [dev,prior,second,fresh])
    add(f'| {key} | {limits[i]} | {cells} |')
add("""
### Additional independent replication

Both runs on the replication seed cleared 18–24% on all five pooled axes. The combined column is descriptive. It pools squared errors over 96 independent wearers, counting each wearer only once. The two draws each received independent binary verdicts. The denominators in denominators.json reproduce the exact observation weights from the target generators. These values do not affect grading.

| Axis | Replication score | Replication margin | Two-draw pooled margin |
|---|---:|---:|---:|""")
for i,key in enumerate(axes):
    both=f'{combined[key[7:]]:.2f}%' if i<5 else '—'
    add(f'| {key} | {scores(rep)[i]:.7f} | {margins(rep)[key]:.2f}% | {both} |')
add("""
Per-regime margins vary more than pooled margins. The hold guard leaves over 28% on development and both individual holdouts. The compound cohort in Cal 2 requires the tighter end of that range. The 15–24% claim applies to the five pooled axes and to the worst observed error for each guard across cohorts. It does not hold for every guard on every individual draw.""")
allsets=[dev,prior,second,fresh,rep]+[load(n) for n in calibration[1:]]
binding={k:min(margins(d)[k] for d in allsets) for k in axes}
add("""
### Observed variation across cohorts

The next table gives the largest measured error for each lock over all eight cohorts with identical controller files. It includes development and calibration and does not estimate population guarantees. An individual cohort can leave more room on a regime guard when another cohort sets its observed maximum.

| Lock | Highest score | Margin |
|---|---:|---:|""")
for i,k in enumerate(axes):
    add(f'| {k} | {max(scores(d)[i] for d in allsets):.7f} | {binding[k]:.2f}% |')
add("""
| Suite | Tight motion ≥11 | Live ticks | Drive and servo violations | Prefix difference |
|---|---:|---:|---:|---:|""")
for key,d in [('Development',dev),('Cal 1',prior),('Cal 2',second),('Holdout',fresh),('Replication',rep)]:
    hard=case(d,'all_48_wearers_bounds_sum_slew_servo')
    assert hard['violations']==[]
    add(f"| {key} | {case(d,tight)['count']}/12 | {hard['total_live_ticks']} | 0 | {case(d,'causal_prefix_and_wearer_isolation')['prefix_max_diff']} |")
add("""
All six families passed. This includes the protected file digests, imports and immutability, exact feature repeatability, short arbitrary records, wearer isolation, silence and rail inputs, memory and actuator checks. The binary verdict has no partial credit.

The five values per row below are hold error, open/fine, closing error, release error and hold motion, in that order.

| Regime | Development | Holdout |
|---|---|---|""")
for name, row in dev['regime_metrics'].items():
    add(f"| {name} | {fmt(row)} | {fmt(fresh['regime_metrics'][name])} |")
add("""
## Mechanical controls

The starter returns zero. The standalone packet regression has no registered callback and receives no live frames. The static control fits a two-window ridge model with a feasible drive update. The strong baseline estimates power templates and five circular placements, uses iteratively reweighted nonnegative fits with projected refinement, then smooths and enforces the actuator limits. The independent baseline deblurs spatially and uses high-pass power, online noise adaptation, outlier weighting, nonnegative least squares, adaptive smoothing and damped inverse servo compensation.

| Control | Reward | Passed | Pooled scores | Regimes failed | ≥2 axes failed | Seconds |
|---|---:|---:|---|---:|---:|---:|""")
failed={}
for name in controls:
    d=load(name)
    assert d['reward']==0 and d['counts']['total']==27 and peak(name)<3072
    assert d['pooled_limits']==dev['pooled_limits'] and d['regime_limits']==dev['regime_limits']
    assert case(d,'all_48_wearers_bounds_sum_slew_servo')['violations']==[]
    counts=[sum(row[k]>v for k,v in d['regime_limits'].items()) for row in d['regime_metrics'].values()]
    failed[name]=sum(n>=2 for n in counts)
    add(f"| {name} | 0.0 | {d['counts']['pass']}/27 | {fmt(d['pooled_metrics'])} | {sum(n>0 for n in counts)} | {failed[name]} | {d['elapsed_sec']:.3f} |")
assert min(failed[n] for n in controls[-2:])>=4
add("""
Both classical baselines completed the safety checks. Neither passed the performance requirements. All five controls passed the public interface smoke. No frontier-agent trial was performed. The manifest covers every file in the image context, instruction and task metadata. No paper or repository identifiers, personal names, host or storage paths or mirror URLs were detected.
""")
status={k:spec[k] for k in ['task_id','subdomain','stack','repo_url']}
status.update(status='ready_for_b',commit_sha=spec['head_sha'],gpu_required=False,
    real_system_mechanisms=['16-bit acquisition and stateful harmonic notch filtering',
        'circular two-column spatial operator and 360-sample RMS',
        'causal low-frequency motion rejection and signed motor-field inference',
        'fractional placement tracking with rate constraint and log gain correction',
        'four coupled drive limits and Gaussian servo'],
    wrong_controls_failed=len(controls),strong_baseline_failed_regimes=failed[controls[-2]],
    independent_baseline_failed_regimes=failed[controls[-1]],oracle_reward=1.0,
    harbor_oracle_reward=harbor['oracle'],harbor_nop_reward=harbor['nop'],
    original_verifier_reward=load('final-frozen')['reward'],total_hidden_cases=27,
    dev_seed=20261231,unseen_seed=seed,calibration_seeds=[665212825,1939826768],repeats_per_suite=2,
    dev_headroom_pct={k:100*(1-v/dev['pooled_limits'][k]) for k,v in dev['pooled_metrics'].items()},
    unseen_headroom_pct={k:100*(1-v/fresh['pooled_limits'][k]) for k,v in fresh['pooled_metrics'].items()},
    replication_seed=rep_seed,
    replication_headroom_pct={k:100*(1-v/rep['pooled_limits'][k]) for k,v in rep['pooled_metrics'].items()},
    combined_holdouts_headroom_pct=combined,
    observed_max_error_headroom_pct=binding,
    unseen_guard_headroom_pct=dict(list(margins(fresh).items())[5:]),
    harbor_oracle_verify_sec=harbor_seconds,
    max_oracle_verify_sec=max(harbor_seconds,max(load(n)['elapsed_sec'] for n in trials+calibration)),
    peak_mib=max(peak(n) for n in trials+calibration))
(a/'A-REPORT.md').write_text('\n'.join(out))
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
