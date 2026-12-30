from pathlib import Path
import json, re, datetime, sys
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
logs=a/'repair-logs'
def read(name):
    return json.loads((logs/name/'results.json').read_text())
def reward(name):
    return float((logs/name/'reward.txt').read_text())
def compare(d,e):
    assert {k:v for k,v in d.items() if k!='peak_bytes'} == {k:v for k,v in e.items() if k!='peak_bytes'}
out=[]
put=out.append
dev,fresh,review=map(read,['dev1','fresh1','review-tempered'])
unseen=read('unseen1')
for k in ('dev','fresh','unseen'):
    compare(read(k+'1'),read(k+'2'))
    assert reward(k+'1')==reward(k+'2')==1
assert dev['cases'][:48]==review['cases'] and reward('review-tempered')==1
axes=dev['axes']
caps=[list(map(float,row.split('|')[-3:-1])) for row in (t/'environment/CONTRACT.md').read_text().splitlines() if row.startswith('| ') and row.split('|')[1].strip().lower() in axes]
put('''# Role A repair and validation

## Biomedical execution

PROVENANCE.md maps the paper and verified checkout to the fixed implementation. Each of 64 scanner calibrations contains ten unlabeled frames. Eight independent frames from the same scanner test the adapted single-frame head. The two pulse-echo models transport complex scatterers and a material capsule through pressure, bending, rotation and probe translation. One superposes interfaces on the envelope. The other modulates the scattering amplitude, with larger decoder bias and independent clutter. These synthetic results apply only to the engineering benchmark.

Both submitted modules must change. The worker enters them through the pinned flip-restoring pipeline. Six other source hashes are fixed. The parent checks full-grid Jacobians and runs the seven updates itself. The upstream bilinear pull, residual-weighted temporal similarity, warped local foreground and global background cosine losses, detached segmentation targets and temperature-scaled teacher loss all enter the gradient. Only the learned weights transfer to deployment.

The oracle matches speckle patches, fits a robust quadratic field and refines it with symmetric gradients. Transported logit differences separate changing errors from persistent feature bias. A weak capsule can pull a free multiscale echo fit toward clutter. When transported residuals are small the repair now penalizes deviations from a radial profile shared across opposing directions, with angular shape, center and bending terms fitted per frame. Echo energy still locates the zero level. Bidirectional compounding composes coordinates before sampling. Tempering high-confidence logits compensates for sharpening during head adaptation. The solver receives no case indices, labels or deployment samples.

## Frozen review regression

The original five reviewer files are preserved under review-frozen. Their hashes match b-freeze.sha256. The repaired solution passed all 62 checks on this unchanged suite in offline Docker. The expanded verifier reproduced all 48 individual records exactly. The weak-capsule limit remains 0.031.

| Case | Prior supervision | Repaired supervision |
|---|---:|---:|''')
for i,prior in enumerate([.029491964727640152,.05317676067352295,.031041856855154037,.022221624851226807],32):
    put(f"| {i} | {prior:.9f} | {dev['cases'][i]['metrics'][1]:.9f} |")
v=dev['families']['weak_capsule']['metrics'][1]
put(f'| Mean | 0.033983052 | {v:.9f} |\n\nWeak-capsule headroom is {100*(1-v/.031):.2f}%.')
put('''
The reviewer suite alone allowed the original strong control to miss two or more axes in only one regime. Four original multiplicative scattering regimes now extend the twelve reviewer regimes. All five pooled ceilings were tightened for the new mix. Regime limits and individual safety bounds are unchanged. The public contract gives the new counts and thresholds.

## Repeated offline tests

The development streams use 831739 + 107i and seed 719 with independent regime and case indices. The first stress streams used 731627282 + 107i and 1609740686. These exposed overlap and tail margins of 14.65% and 13.06% despite full reward. They were retained as regression tests after revising the temperature profile. Scoring limits stayed fixed. After final-freeze.sha256 a new unseen pair of seeds was drawn with the system random source, giving 1687964083 + 107i and 1585841879. Only the seeds differ. Each pair ran consecutively in clean ARM64 CPU containers. All case and aggregate results matched exactly between repeats, excluding memory sampling. Headroom is 100 times one minus the ratio of error to ceiling. Worst denotes the maximum regime mean per axis.

| Lock | Axis | Limit | Dev | Margin | Regression | Margin | Unseen | Margin |
|---|---|---:|---:|---:|---:|---:|---:|---:|''')
for j,lock in enumerate(['Pooled','Worst']):
    for i,axis in enumerate(axes):
        cap=caps[i][j]
        vals=[max(v['metrics'][i] for v in d['families'].values()) if j else d['families']['pooled']['metrics'][i] for d in [dev,fresh,unseen]]
        put(f'| {lock} | {axis} | {cap} |'+''.join(f' {x:.8f} | {100*(1-x/cap):.2f}% |' for x in vals))
put('''
All five pooled axes bind within 18–24% across the three suites. The regime ceilings also protect against localized failure. Three worst-regime margins exceed 24% (development supervision, unseen motion and unseen overlap). None exceeds 28%. Easier individual regimes, including the repaired weak capsule, have more room against the common ceiling. No ceiling was relaxed to pass an oracle.

| Run | Checks | Reward | Seconds | Sampled RSS bytes | Det min | Det max | Area deviation | Frame error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|''')
for k in ['review-tempered','dev1','dev2','fresh1','fresh2','unseen1','unseen2']:
    d=read(k)
    sec=re.search(r'seconds (\d+)',(logs/k/'run.log').read_text())[1]
    vals=[fun(r[q] for r in d['cases']) for q,fun in [('det_min',min),('det_max',max),('area',max),('worst',max)]]
    put(f"| {k} | {d['counts']['pass']}/{d['counts']['total']} | {reward(k)} | {sec} | {d['peak_bytes']} |"+''.join(f' {x:.7f} |' for x in vals))
put('''
All oracle interface, source, finiteness and execution checks passed. Each case passed determinant [0.55,1.55], area deviation ≤0.10 and frame error ≤0.065. The process sampler sums parent and worker RSS every 50 ms. It can double-count shared pages or miss short spikes. Docker also enforced a 3 GiB limit. No GPU or external data was used.

## Control results

| Control | Passed | Failed | Reward | Pooled failures or rejection | Regimes missing ≥2 axes |
|---|---:|---:|---:|---|---:|''')
for c in ['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','reviewer_strong']:
    k='final-'+c
    d=read(k)
    assert reward(k)==0
    misses=[key for key,v in d['families'].items() if key!='pooled' and len(v.get('failed',[]))>=2]
    if c=='strong_competent_baseline':
        assert len(misses)>=4
        strong=misses
    failure=d['error'] or ', '.join(d['families']['pooled']['failed'])
    put(f"| {c} | {d['counts']['pass']} | {d['counts']['fail']} | {reward(k)} | {failure} | {len(misses) if not d['error'] else 'Rejected'} |")
put('\nThe static control uses affine projection of dense optical flow and averaged logits. The strong control uses bidirectional dense inverse search, robust quadratic projection, transported regression, multiscale echo fitting and weighted temporal consensus. Its multi-axis failures occurred in '+', '.join(strong)+'. The extra reviewer control uses phase initialization, multiscale Gauss–Newton, normal-profile bias regression and bidirectional inverse-flow smoothing.')
put('\n| Strong control regime | Motion | Supervision | Overlap | Flicker | Tail | Failed axes |\n|---|---:|---:|---:|---:|---:|---|')
for key,v in read('final-strong_competent_baseline')['families'].items():
    put(f'| {key} |'+''.join(f' {x:.7f} |' for x in v['metrics'])+' '+(', '.join(v['failed']) or 'None')+' |')

job=next((a/'repair-jobs/final-oracle').glob('*/result.json'))
trial=json.loads(job.read_text())
assert trial['exception_info'] is None and trial['verifier_result']['rewards']['reward']==1
native=json.loads((job.parent/'verifier/results.json').read_text())
compare(dev,native)
times=trial['verifier']
elapsed=(datetime.datetime.fromisoformat(times['finished_at'])-datetime.datetime.fromisoformat(times['started_at'])).total_seconds()
put(f'''
## Native execution and audit

Harbor 0.28.0 ran the final oracle with the explicit no-network policy and the shared verifier. It returned 1.0 with zero exceptions and {native['counts']['pass']} checks passed. The native verification step took {elapsed:.3f} seconds, with a timeout of {600/elapsed:.2f}× that duration. Its complete numerical results matched dev1. See repair-jobs/final-oracle and repair-logs. The ARM64 image uses the authorized imaging base and zero GPUs. Both smoke checks passed. The public manifest covers all 13 public files, including the changed task policy and contract.

Reproduce from the private authoring directory after building the tagged environment. Run `bash repair-run.sh repeat oracle`, then repeat with a third argument of `$PWD/unseen`, `$PWD/repair-stress` or `$PWD/review-frozen`. Substitute a control directory name for oracle to replay that control. The original reviewer report and its hashes remain historical records.
''')
print('\n'.join(out))
