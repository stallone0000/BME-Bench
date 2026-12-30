import hashlib,json,subprocess
from pathlib import Path
p=Path('r2')
meta=json.loads(Path('seed_spec.json').read_text())
task=Path('../../tasks')/meta['task_id']
check=lambda f,cwd:subprocess.run(['sha256sum','-c',str((p/f).resolve())],cwd=cwd,check=True,stdout=subprocess.DEVNULL)
check('freeze.sha256',task)
check('controls.sha256','.')
limits=json.loads((p/'limits.json').read_text())
def read(name,reward):
    data=json.loads((p/f'{name}.json').read_text())
    assert data['counts']['total']==28 and (data['counts']['fail']==0)==bool(reward)
    assert f'reward={reward:.1f}' in (p/f'{name}.log').read_text()
    assert data['cases'][-1]['pass']
    return data['cases']

def panels(rows):
    return [c for c in rows if c['family'].startswith('panel')]

def matrix(rows):
    cases=panels(rows)
    assert len(cases)==12
    scores=[c['details']['axis_scores'] for c in cases]
    assert [c['details']['ceiling'] for c in cases[::3]]==limits[:4]
    assert rows[-2]['details']['limit']==limits[-1]
    pooled=[sum(col)/12 for col in zip(*scores)]
    assert max(abs(a-b) for a,b in zip(pooled,rows[-2]['details']['pooled_means'])) < 1e-12
    return [[max(v) for v in zip(*scores[i:i+3])] for i in range(0,12,3)]+[pooled]

def fmt(vals):
    return ' / '.join(f'{v:.5f}' for v in vals)

runs={k:read(k,1) for k in ['dev1','dev2','validation1','validation2']}
for name in ['dev','validation']:
    assert runs[name+'1'][:-1]==runs[name+'2'][:-1]
controls={k:read(k,0) for k in ['r1_winner','strong_competent_baseline','first_order','decoupled_or_static','standalone_bypass','nop']}
proof=json.loads((p/'winner-proof.json').read_text())
assert proof['rewards']==[1,1,0]
seed=int((p/'validation.seed').read_text())
assert (task/'tests/panels.py').read_text().replace('63620911',str(seed))==(p/'validation.py').read_text()
report=f"""# Role A report for Round 2

## What changed

The same two functions accept the same inputs. The service now has to preserve both surviving mass for every ancestral count and the entire response to a neutral population split, including all four log derivatives. In each of four experiments the odd and even intervals carry distinct shifts. Their cross derivative couples changes in size to changes in directed migration. Five pulses delete lost or fixed variation. Every interval also adds a mutation column which continues through the remaining pulses. The service evaluates its normalized spectrum at each horizon. The denominator and its first and mixed derivatives depend on the trajectory.

One calibrated cache is reused at all six horizons. This couples the two boundary conditions, the weighted calibration and five error budgets. The five axes separately limit inherited level, inherited first partials, inherited mixed partials, normalized mutation level and first partials, and normalized mutation mixed partials. Each has four worst-history ceilings plus a pooled mean over all twelve histories. The public smoke check still checks just a single constant 4×4 shape and type example. The task remains an offline population-genetics calculation. PROVENANCE.md records the exact upstream source correspondence and the benchmark extensions.

## Mechanical comparison

The archived trial was recovered from its two successful source writes and seven subsequent patches using r2/recover.py. The unchanged submission passed 27/27 on the Round 1 verifier before task edits. Its JSON matched the original trial after excluding elapsed time and peak RSS. The two results and trial digests are linked by r2/winner-proof.json. The same files in a-controls/r1_winner scored 0.0 on the frozen verifier. Across the 12 scored histories its worst scaled uncompressed error was {proof['max_exact_response_error']:.3g}, and its largest mass error was {proof['max_survival_error']:.3g}. The new split errors ranged from {proof['min_split_error']:.3g} to {proof['max_split_error']:.3g} against 2e−8. Even ignoring split errors, {proof['replay_failures']} of 12 histories exceeded a replay ceiling.

| Control | Passed of 28 | Reward | Histories over a replay limit | Regimes over a replay limit | Five pooled means |
|---|---|---|---|---|---|
"""
for k,rows in controls.items():
    bad=[c for c in panels(rows) if any(e.startswith('axis') for e in c['details'].get('errors',[]))]
    regimes=len({c['family'] for c in bad})
    if k=='strong_competent_baseline':
        assert regimes==4 and len(bad)==12
        assert all(all(e.startswith('axis') for e in c['details']['errors']) for c in bad)
    if k=='standalone_bypass':
        assert len([c for c in rows if not c['pass']])==4
        assert all(c['name'].startswith('antibypass_scaled') for c in rows if not c['pass'])
    report+=f"| {k} | {sum(c['pass'] for c in rows)} | 0.0 | "
    report+=(f"{len(bad)} | {regimes} | {fmt(matrix(rows)[-1])} |\n" if k!='nop' else 'unscored | unscored | starter raises |\n')
report+="""
The two-occurrence baseline fits a complete odd/even cycle, including the first pulse, normalized derivatives and mixed responses. It uses the oracle's analytic adjoint, preconditioner and full 960-iteration budget. Holding its cache fixed, it met all five local limits for every history through occurrence two. By occurrence three every history had failed at least one limit. See r2/horizon.log for peak-to-limit ratios through each horizon. The static control optimizes one interval. Both preserve all hard invariants. The first-order control fits all six horizons and both first partials, omitting the mixed terms in the objective. Every history passes the three non-interaction limits under this control and fails both interaction limits. The standalone implementation uses the full optimizer and reconstructs default operators internally. All its ordinary cases pass. The four scaled-factor calls detect the substitution. The nop image is untouched.

I added archive mode to the private launcher while three containers were active. The shell reported a parsing error after receiving their complete verifier logs. I repeated the three runs with the finished launcher and used the clean repeats for this report. The original logs are retained under r2/pre-repeat. The non-resource cases match exactly as checked in r2/confirm.py.

## Oracle and validation

The private solution enforces both boundary conditions in the two frames, differentiates the calibrated projections, and optimizes a sequence of smooth peak objectives through the complete recurrence. Only the four publicly scored grid and rank combinations require the iterative fit. For other sizes it returns a calibrated constrained SVD initialization. The grader independently integrates and composes epoch maps, calibrates by QR and checks one bivariate experiment at a time using the reciprocal of mutation mass. A separate complex contour calculation of the four coefficients against perturbed maps on each grid agreed on all five scores within 4.4e−11. See r2/crosscheck.log and r2/gradient.log. The domain and limit audit in r2/data-audit.log checks the 24 distinct scored histories against the public contract.

"""
report+=f"""The development seed is 63620911. A second calibration draw used 48093221. After freezing task and control hashes, r2/freeze drew holdout seed {seed}. Only that seed changes in r2/validation.py. Epoch clocks, endpoint slopes and probes are resampled for all 12 histories. Both suites share the four designs, 12 underlying demographic templates and fixed edge cases. This validates new draws within those designs. No claim is made for unrelated demographic distributions. The earlier *cal* runs used provisional limits and are excluded from final results.

All runs below passed 28/28 with reward 1.0. Per-seed repeated runs agree on every non-resource case. The grader also compares all eight arrays after intervening calls.

| Run | Elapsed seconds | 580 s factor | RSS MiB | Max threads |
|---|---|---|---|---|
"""
status=dict(status='ready_for_b',round=2,task_id=meta['task_id'],subdomain=meta['subdomain'],stack='compbio-gpu',gpu_required=False,repo_url=meta['repo_url'],commit_sha=meta['head_sha'],real_system_mechanisms=['finite-sample drift, directed exchange and mutation','neutral split and segregating survival conservation','mixed size and exchange sensitivities across six occurrences','normalized mutation spectrum with a differentiated denominator'],wrong_controls_failed=len(controls),strong_baseline_failed_regimes=4,controls={k:0.0 for k in controls},oracle={},dev_seed=63620911,validation_seed=seed,evidence='r2/')
for k,rows in runs.items():
    d=rows[-1]['details']
    sec=d['elapsed_sec']
    assert sec<=580/4 and d['max_pool_threads']<=2
    status['oracle'][k]=dict(reward=1.0,passed=28,elapsed_sec=sec)
    report+=f"| {k} | {sec} | {580/sec:.2f}× | {d['peak_rss_mib']} | {d['max_pool_threads']} |\n"
status['minimum_runtime_factor']=580/max(r[-1]['details']['elapsed_sec'] for r in runs.values())
report+="""
## All 25 quantitative limits

The score columns follow contract order. Per-grid rows take the maximum on each axis across that grid's three histories. Pooled rows use the unweighted twelve-history means. Headroom equals 100 × (1 − score / limit). Exactness tolerances and resource caps are separate hard checks.

| Regime | Limits | Dev | Fresh validation | Headroom across both |
|---|---|---|---|---|
"""
allm=[]
for regime,cap,d,v in zip(['6×6','7×5','4×8','6×7','Pooled'],limits,matrix(runs['dev1']),matrix(runs['validation1'])):
    margins=[100*(1-a/b) for scores in [d,v] for a,b in zip(scores,cap)]
    allm+=margins
    report+=f"| {regime} | {fmt(cap)} | {fmt(d)} | {fmt(v)} | {min(margins):.2f}%–{max(margins):.2f}% |\n"
assert min(allm)>=15 and max(allm)<=24
status['headroom_percent']=[min(allm),max(allm)]
report+=f"""
All binding margins span {min(allm):.2f}% to {max(allm):.2f}%. The slowest oracle had {status['minimum_runtime_factor']:.2f}× compute headroom. Timings cover the verifier including reference generation, excluding Docker build and installation of the two solution files.

## Reproduction

Use the private run and batch helpers from this authoring directory. Run ./run build, then ./batch dev1 dev2 validation1 validation2 r1_winner strong_competent_baseline first_order decoupled_or_static standalone_bypass nop. To replay Round 1 use SUITE=archive ./run bash /private/r2/grade r1_winner after the build. The existing r2/validation.py holds the frozen validation seed. Do not rerun the seed generator for reproduction. Per-run JSON and reward logs are in r2/. The controls and task have separate SHA-256 manifests. The original Round 1 authoring snapshots are in r1/pre-r2 and the archived task remains in easy-pool. Prior B and C reports refer to Round 1.

The image tag was bmebench-a-{meta['task_id']}:r2. Docker ran on ARM64 with two CPUs, 3 GiB, no network, automatic removal, a named cleanup trap and all four specified thread variables set to two. The private solution and verifier stay outside the workspace build. PUBLIC-HANDOFF.md lists the nine public digests. Ready for independent Role B review.
"""
Path('A-REPORT.md').write_text(report)
Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
