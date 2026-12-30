"""Recompute the Round 1 audit from full precision Docker receipts."""
from pathlib import Path
import json, re, hashlib, math, statistics as st, sys
base = Path(__file__).resolve().parent
task = base.parent.parent/'tasks'/base.name
out = base/'results/r1'
def get(k):
    d = json.loads((out/f'{k}.json').read_text())
    s = (out/f'{k}.log').read_text()
    assert d == json.loads(s.split('BEGIN_JSON\n')[1])
    assert 'Traceback' not in s and 'command not found' not in s and 'F00_verifier_crash' not in d['families']
    for name in ['reward','elapsed_ms','peak_bytes']:
        d[name] = float(re.search(f'^{name} (.*)$',s,re.M)[1])
    assert d['reward']==float(d['counts']['fail']==0)
    return d
for row in (out/'frozen.sha256').read_text().splitlines():
    digest,f = row.split()
    assert hashlib.sha256((task/f).read_bytes()).hexdigest()==digest
    if f.startswith('tests/'):
        assert (task/f).read_bytes()==(base/'a-verifier'/Path(f).name).read_bytes()
dev,val = 32792411,int((base/'validation.seed').read_text())
runs = {k:get('oracle.'+k) for k in ('dev1','dev2','val1','val2')}
for i,(k,d) in enumerate(runs.items()):
    assert d['suite_seed']==(dev if k.startswith('dev') else val)
    assert d['reward']==1 and d['counts']['total']==127 and d['elapsed_ms']<225000
    if i%2:
        other = runs[k[:-1]+'1']
        for obj in ('regime_means','metrics','families'):
            assert d[obj]==other[obj]
        assert [x for x in d['cases'] if not x['family'].startswith('F07')]==[x for x in other['cases'] if not x['family'].startswith('F07')]
wrong = {k:get(k+'.dev') for k in ('r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop')}
archived = get('r0_winner.archived')
assert archived['reward']==1 and archived['counts']['pass']==125
for d in wrong.values():
    assert d['reward']==0 and d['suite_seed']==dev
a,b = runs['dev1'],runs['val1']
keys = list(a['metrics'])
def misses(d):
    return {r:[k for k in keys if v[k]>a['metrics'][k]['regime_ceiling']] for r,v in d['regime_means'].items()}
strong = wrong['strong_competent_baseline']
count = sum(len(row)>=2 for row in misses(strong).values())
assert count>=4
assert len(wrong['r0_winner']['regime_means'])==12
for d in (a,b):
    for k,limits in d['metrics'].items():
        vals=[row[k] for row in d['regime_means'].values()]
        assert math.isclose(st.mean(vals),limits['pooled']) and max(vals)==limits['max_regime']
        for metric,cap in [('pooled','pooled_ceiling'),('max_regime','regime_ceiling')]:
            assert .15<=1-limits[metric]/limits[cap]<=.24,(k,metric,limits)
lines=[]
add=lines.append
add('''# Role A · Round 1 engineering report

## Scope and evidence

This is an offline EEG restoration experiment on a synthetic phantom, T01_BSP on the CPU neuro-signal stack. The earlier B and C reports were read in full. They covered the archived version. This report documents the new Role A tests. Independent Role B verification is still required.

The official upstream checkout and paper mapping are in PROVENANCE.md. The same two class methods, frozen prefixes, 512-double channel, worker protocol and reverse diffusion code remain in use. An independent 8-second calibration bank goes through PCAEmbedder.pca_encoder. GaussianDiffusion.q_sample generates the corrupted target. The source and target workers execute the submitted class methods independently. The verifier runs hash-checked upstream code for p_mean_variance, the unclipped clean reconstruction and inv_pca_decoder with physical scale. The simulator supplies three simultaneous impaired views of 8 leads sampled at 200 Hz. One suite contains 240 independent 30-second recordings, 7,200 patches and 11,520,000 clean scalp samples.

## Structural change

The old estimator discarded each patch's artifact vector after projecting it out. The new 16-dimensional standardized state carries the neural and motion coordinates jointly through up to four consecutive transitions with changing rotation, damping and correlated innovations. Either dwell expiry irreversibly resets that state. A separate polarity relay remembers contact history across neural renewals. Polarity acts upstream of additive interference. Two-second all-view losses interrupt the bursts. The present signal can therefore depend on earlier artifact evidence, later observations and relay history even when its own source packet is absent.

The reference retains 64 data-dependent linear statistics per patch and reconstructs the quadratic terms from calibration. It considers each episode length with Gaussian filtering and smoothing, sums over renewal events with relay and both remaining durations, and combines within-episode and cross-reset covariances. Terminal episodes are censored. The checks include scalp reference, subspace, joint countdown mass, positive semidefinite pair blocks, directional perturbations, replay and code reuse. Both stages run under the memory and time limits, with offline access to the full recording explicitly allowed.

The initial pilot showed that the two-patch model could meet aggregate limits while missing precise moments. The final acquisition stresses longer bursts under repeated receiver loss. Five dual limits cover voltage, first differences, outage voltage, rhythm power and joint uncertainty. Timing moved from a noisy realized Brier average to a hard posterior check on every cell in one full record per regime. The independent checker uses full segment covariance integrals and a per-patch recursion with explicit age. Four further probes sum complete paths and condition in measurement space for mean, covariance, adjacent cross-covariance and timing. See a-verifier/clocks.py and a-verifier/audit.py. The separate dense_check.py run covers five more cases, including two patches with unrestricted clock tables. Both starter and solved smoke checks passed. The final separate dense check had maximum absolute error below 4.2e-11. The full-record clock checks on dev and validation had maximum absolute error below 8.2e-11.

The twelve exposures cover calibrated rhythms, sharp transients, positive correlated gaps, stronger shared motion, negative correlation, large delays, synchronized expiry, bridged channels, more heavily corrupted targets, lower corruption, anisotropic bursts and compound interference. Scored recordings place two missing seconds every five seconds. The hidden drives retain their stochastic, coupled renewals during these intervals. Trial selection is independent of the realized outcome.

## Docker runs
''')
add(f'Dev seed **{dev}**, fresh validation seed **{val}**. The seed draw followed the file and threshold freeze. The new seed changes the simulator, edge fixtures, calibration and perturbation streams. All reported repetitions match exactly on all 60 individual scores, pooled results, check outcomes and non-resource details. No score is normalized to the oracle.\n')
add('| Run | Reward | Checks | Test wall s | Timeout factor | RSS MiB | Cgroup peak MiB |\n|---|---:|---:|---:|---:|---:|---:|')
for k,d in runs.items():
    sec=d['elapsed_ms']/1000
    add(f"| {k} | {d['reward']} | {d['counts']['pass']}/{d['counts']['total']} | {sec:.3f} | {900/sec:.2f}× | {d['peak_rss_mib']:.2f} | {d['peak_bytes']/2**20:.1f} |")
add(''' 
## Dual ceilings

Headroom is 100 × (1 − score / ceiling). The two binding values are the pooled score and the largest of the twelve regime scores for each axis. Each regime must independently meet the same per-regime ceiling. Easier individual cells can have more margin. All individual values follow below. Across both suites, the largest such nonbinding margin is 38.1% for the uncertainty of the development compound regime. The per-axis worst regime and pooled limits both stay within the requested 15–24% interval. Hard equality, conservation and tolerance checks use pass counts separately.

| Metric | Lock | Ceiling | Dev | Margin | Unseen | Margin |
|---|---|---:|---:|---:|---:|---:|''')
for k in keys:
    for lock,c in [('pooled','pooled_ceiling'),('max_regime','regime_ceiling')]:
        cap=a['metrics'][k][c]
        u,v=[x['metrics'][k][lock] for x in (a,b)]
        add(f'| {k} | {lock} | {cap} | {u:.6f} | {100*(1-u/cap):.2f}% | {v:.6f} | {100*(1-v/cap):.2f}% |')
def scoretable(data):
    add('\n| Case | '+' | '.join(keys)+' |\n|---|'+'---:|'*len(keys))
    for label,values in data:
        add('| '+label+' | '+' | '.join(f'{float(v):.5f}' for v in values)+' |')
for title,d in [('Dev',a),('Unseen',b)]:
    add('\n### '+title)
    scoretable((r,row.values()) for r,row in d['regime_means'].items())
add('''
## Negative controls

The original two patch hunks were recovered from the successful trial, preserved beside the reconstructed files under a-controls/r0_winner and installed unchanged in every replay. verify_replay.py validates them against the raw session. The exact file digests are in results/r1/winner.sha256. The archived run passed 125/125 and earned 1.0. On the new task it still passed the worker, physical invariant and perturbation checks. It failed the quantitative and posterior checks. The two-patch baseline retains exact correlated observation statistics, polarity, renewal probabilities, full-record evidence and posterior pair moments under a model that restarts continuous tracking every two patches. The static control restarts every patch. The independent client runs the complete solution outside the submission modules. The untouched control leaves the starter in place. Neither off-path run reaches quantitative scoring because the workspace prediction violates the required span.

| Control | Pass / total | Reward | Failed families | Regimes missing ≥2 axes |
|---|---:|---:|---|---:|''')
for k,d in wrong.items():
    fam=', '.join(f[:3] for f,x in d['families'].items() if x['fail'])
    bad=sum(len(row)>=2 for row in misses(d).values()) if d['metrics'] else 'unscored'
    add(f"| {k} | {d['counts']['pass']}/{d['counts']['total']} | {d['reward']} | {fam} | {bad} |")
add('\n### Control pooled scores')
scoretable((k,[v['pooled'] for v in d['metrics'].values()]) for k,d in wrong.items() if d['metrics'])
add('\n### Two-patch control by regime')
scoretable((r,row.values()) for r,row in strong['regime_means'].items())
add("\n### Unseen controls\n")
for k in ['r0_winner','strong_competent_baseline']:
    d = get(k+'.val')
    assert d['suite_seed']==val and d['reward']==0 and len(d['regime_means'])==12
    bad = sum(len(row)>=2 for row in misses(d).values())
    anybad = sum(bool(row) for row in misses(d).values())
    assert bad>=4
    add(f"The {k} replay scored 0.0 on the validation seed with {d['counts']['pass']}/{d['counts']['total']} checks passing. It exceeded at least one quantitative ceiling in {anybad} regimes and at least two in {bad} regimes.\n")
add('## Reproduction and boundaries\n')
add(f'Build the environment with tag `bmebench-a-{base.name}:r1`. The private gate runs each control or installs solution/solve.sh in a fresh network-disabled container with two CPUs, explicit thread limits, a 3 GiB cgroup, automatic removal and an exit cleanup trap. Use `./gate oracle dev1` or `./gate oracle val1` and `./gate CONTROL dev`. The test script uses a single numerical thread for reproducibility. The retained Role A verifier is under a-verifier. Full receipts and hashes are in results/r1. Pilot files are exploratory and excluded from this table. The public manifest is in PUBLIC-HANDOFF.md. No clinical efficacy or retraining claims are made.')
(base/'A-REPORT.md').write_text('\n'.join(lines)+'\n')
print('Verified receipts and report',count)
if '--ready' in sys.argv:
    status=json.loads((base/'r0/A-STATUS.json').read_text())
    status.update(round=1,status='ready_for_b',strong_baseline_failed_regimes=sum(bool(row) for row in misses(strong).values()),
                  strong_baseline_failed_multiple_axes_regimes=count,
                  wrong_controls_failed=5,oracle_runs=len(runs),dev_seed=dev,validation_seed=val,
                  old_winner_rewards=[1.0,0.0],min_runtime_factor=round(900000/max(d['elapsed_ms'] for d in runs.values()),2),
                  real_system_mechanisms=['200 Hz scalp EEG with upstream PCA and diffusion round trip',
                  'Age-varying joint neural and motion state with irreversible dual-clock resets',
                  'Persistent contact polarity and delayed multiview acquisition with packet outages',
                  'Separate workers and bounded code, scalp conservation and calibrated adjacent covariance',
                  'Independent posterior clock and waveform audits'])
    (base/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
