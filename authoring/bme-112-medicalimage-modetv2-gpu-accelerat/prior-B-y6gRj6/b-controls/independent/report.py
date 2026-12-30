import json
from pathlib import Path
from datetime import datetime
base=Path(__file__).resolve().parent
a=base.parents[1]
jobs=a.parents[1]/'synth/b-verify-jobs'
def read(p): return json.loads(p.read_text())
runs={}
def collect(name,d):
    r=read(d/'results.json')
    runs[name]=r
    return (d/'reward.txt').read_text().strip()
lines=['# Independent verification after repair','',
'**Needs Role A repair.** A full classical Lucas–Kanade solver passed every check twice. The previous winner failed. The thresholds and fixtures remained fixed throughout the comparison.','',
'## Public review and design','',
'All 11 public hashes matched. No identifying metadata or internal paths were found in the public build, manifest or instructions. The imaging GPU arm64 base inherits root and the compose file requests one GPU. The immutable decoder integrates residual velocities by scaling and squaring and composes pull fields after native two-head CUDA matching. The deployment and scoring rules were unambiguous.','',
'The new suite was written without opening the solution or the prior verifier. The previous status identified the archived winner. The original suite is preserved under `b-controls/round0`. The new freeze manifest is `b-controls/independent.freeze`.','',
'Seeded material textures and compartments undergo smooth displacements with numerically inverted maps. The generator checks inverse residuals below 1e-7 voxel. It uses 16 pairs with equal weight. Each two-pair regime contributes 12.5% to each mean and each singleton 6.25%. All maxima and topology checks are mandatory.','',
'Brain pairs cover cortical twist (2), ventricular dilation (2), intensity bias (2), thick slices (1) and ghosting (1). Abdominal pairs cover liver excursion (2), renal shear (2), streak artefacts (2), a 16-slice crop (1) and a focal lesion with width 56 (1). Spacing spans 0.8 to 2.2 mm.','',
'Only image arrays and pitches are passed to the isolated worker. Each fresh run checks three source hashes, all 13 native launches per pair, tensor checks and the decoder’s three zero-mode audits. Malformed outputs and nonfinite values fail. No invalid scan input is required by the contract. The parent reduces float64 errors over pooled directions, computes interior tissue and six-neighbor masks from truth, checks full-grid determinants and uses border-replicated trilinear round trips. Bending gives equal weight to each axis and direction. The 23 checks comprise 16 pairs, five means, execution and memory. Early rejection records one failed execution case.','',
'## Native Harbor 0.28.0 on GB10','',
'| Agent | Reward | Verify s | Job s | Exceptions |','|---|---:|---:|---:|---:|']
for name in ['oracle','nop']:
    job=jobs/(a.name+'-'+name)
    d=next(job.glob('*/verifier'))
    reward=collect(name,d)
    trial=read(d.parent/'result.json')
    result=read(job/'result.json')
    def duration(r): return (datetime.fromisoformat(r['finished_at'])-datetime.fromisoformat(r['started_at'])).total_seconds()
    elapsed=duration(trial['verifier'])
    if name=='oracle': seconds=elapsed
    assert trial['exception_info'] is None and float(reward)==trial['verifier_result']['rewards']['reward']
    lines.append(f"| {name} | {reward} | {elapsed:.6f} | {duration(result):.6f} | {result['stats']['n_errored_trials']} |")
mem=runs['oracle']['cases'][1]
gpu=mem['gpu']
total=gpu+mem['rss']
lines+=['',f'600 s allows {600/seconds:.2f} times the oracle verification duration. The 575 s grading and 510 s worker caps both exceed the entire measured verifier time. Peak CUDA reservation was {gpu} bytes ({1-gpu/2**31:.2%} spare). Combined peak was {total} bytes ({1-total/(3*2**30):.2%} spare). Minimum oracle determinant was {min(c["min_j"] for c in runs["oracle"]["cases"][2:18]):.8f}.','',
'Harbor job folders are in `synth/b-verify-jobs` under the task ID with oracle and nop suffixes. Harbor logged a host-side cost-map fallback. The verifier has no network dependency. Private Docker controls ran with networking disabled.','',
'## Discrimination','',
'| Run | Passed | Failed | Reward | Failed acquisition regimes |','|---|---:|---:|---:|---:|']
for name in ['oracle','nop','standalone-bypass','naive','strong-competent-baseline','strong-refined','classical-lk','lk-repeat']:
    if name in runs: reward=str(float(name=='oracle'))
    else: reward=collect(name,base/name/'log')
    r=runs[name]
    count=r['counts']
    failures=len({c['family'] for c in r['cases'] if 'metrics' in c and not c['passed']}) if count['total']==23 else 'unscored'
    lines.append(f"| {name} | {count['pass']} | {count['fail']} | {reward} | {failures} |")
lines+=['','The untouched starter raised its projection exception. A standalone center-of-mass replacement failed decoder integrity. The naive control smooths the first head only. Both older symmetric optical-flow controls use patch matching and cycle correction. The archived winner strong-refined failed tissue and interface means.','',
'The new classical-lk control uses the archived patch projection, robust residual weights, damped 3×3 local normal equations with a two-head prior, smoothing, bidirectional symmetrization and cycle correction. It uses only the supplied module arguments. Both runs used fresh containers. Reproduce from the authoring directory with `bash b-controls/run.sh independent/classical-lk independent/lk-repeat`.','',
'## Continuous limits','',
'Headroom is the unused fraction of the limit. Each maximum is the worst of 16 pairs.','',
'| Metric | Oracle | Classical LK | Archived winner | Limit | Oracle headroom |','|---|---:|---:|---:|---:|---:|']
def score(name,k,peak):
    cases=runs[name]['cases']
    return max(c['metrics'][k] for c in cases[2:18]) if peak else next(c['value'] for c in cases if c['name']==k)
details=[]
for k,mean,peak in zip(['tissue','interface','volume','roundtrip','bending'],[.19,.32,.046,.0072,.0185],[.30,.49,.068,.0125,.026]):
    for j,limit in enumerate([mean,peak]):
        x,y,z=[score(n,k,j) for n in ['oracle','classical-lk','strong-refined']]
        assert y==score('lk-repeat',k,j)
        title=k+[' mean',' max'][j]
        lines.append(f'| {title} | {x:.10f} | {y:.10f} | {z:.10f} | {limit} | {1-x/limit:.2%} |')
        details.append(f'{title} {x}/{y}/{limit}')
lines+=['','All oracle margins exceed 15% and are wider than the preferred 15–24% range. The classical solver matches or beats several oracle scores. Worst-pair volume change and round trip show the clearest separation. Validate any revised limits on independent pairs. Recalibrate the acquisition and motion difficulty against this solver before release.']
(a/'B-REPORT.md').write_text('\n'.join(lines)+'\n')
(a/'B-STATUS.json').write_text(json.dumps(dict(status='needs_a_repair',defects=['STRONG_BASELINE_PASSED: classical-lk earned 1.0 twice, 23/23 both times. Oracle/baseline/limit. '+', '.join(details)]),indent=2)+'\n')
