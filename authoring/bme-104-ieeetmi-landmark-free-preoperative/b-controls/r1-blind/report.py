from pathlib import Path
from datetime import datetime
import json
b=Path(__file__).resolve().parent
a=b.parent.parent
t=a.name
jobs=Path('synth/b-verify-jobs')
read=lambda p:json.loads(p.read_text())
times={}
for mode,expected in [('oracle',1.),('nop',0.)]:
    job=jobs/(t+'-'+mode)
    stats=read(job/'result.json')['stats']
    assert stats['n_completed_trials']==1 and stats['n_errored_trials']==0
    trial=next(job.glob('*/verifier'))
    assert float((trial/'reward.txt').read_text())==expected
    r=read(trial.parent/'result.json')
    assert r['exception_info'] is None
    start,end=[datetime.fromisoformat(r['verifier'][k].replace('Z','+00:00')) for k in ('started_at','finished_at')]
    times[mode]=(end-start).total_seconds()
    assert read(trial/'results.json')==read(b/('native-'+mode+'.json'))
assert times['oracle']*4<=600
modes=['native-oracle','native-nop','nop','standalone-bypass','static','strong-competent-baseline','archived']
results=[read(b/(k+'.json')) for k in modes]
for j,r in enumerate(results):
    assert r['counts']['total']==242 and bool(r['counts']['fail'])==bool(j)
    if j>=4:
        assert r['cases'][91]['pass']
        assert sum(r['families'][f]['fail']>0 for f in ['roll','range','instrument','clipping','reversal','combined'])>=2
lines=[]
emit=lines.append
emit("""# Round 1 independent verification

The public handoff's ten SHA-256 values matched. Inspection found no publication, account, machine, mirror or internal path identifiers in the public inputs. The authorized imaging ARM64 base inherits root. The public contract and zero GPU allocation specify CPU execution. The private checkout at commit `60d6c1b30d57148e6bc0c97fd1fab0f68cc0f079` confirms the camera lift, weighted Procrustes fit, Euler correction and pyramid warp lineage. The task uses synthetic data and reduced response fields. It exercises the registration stages without a learned image front end.

I moved the previous verifier aside unread and froze four new files before opening the reference or controls. The manifest is in `b-controls/r1-blind/freeze.sha256`. No public or solution files were changed.

## Workloads and scoring

Each regime uses three distinct CT surface meshes with 1,093, 1,321 and 1,579 vertices in rotating order. Seeds are 718407 + 113 times the zero-based regime index + patient index. Random roll, tool coverage, calibration drift, noisy descriptor blends, range spikes and separate truth and submission histories apply throughout. The first two loads excite the six bed responses. All first-hit triangles touching the support are excluded from observations for the final three epochs.

| Regime | Reliable descriptors before spikes | Spike fraction up to | Dropout probability | Distinguishing stress |
|---|---:|---:|---:|---|
| Roll | 599 | 12% | 9% | Arbitrary roll with narrow tool |
| Range | 525 | 20% | 12% | Alternating 1.4 and 0.7 scale endpoints |
| Instrument | 506 | 15% | 23% | Wide oblique occluder |
| Clipping | 540 | 14% | 10% | Alternating vertical offsets of 14 mm |
| Reversal | 521 | 13% | 14% | Near-opposite loads at norm 1.249 |
| Combined | 422 | 20% | 24% | Endpoint scale, offsets, strong reversals and heavy aliasing |

Two independent generations produced the same input digest in `audit.log`. Minimum reference dilation distance was 8.98635652 mm and minimum augmented singular value was 0.01901278. Every acquisition had at least 300 joint inliers and 5,013 positive depths. The audit checked barycentric reprojection, closed mesh counts, exposure and subsequent exclusion of bed modes.

The main container stages regular Python sources, verifies fixed files by digest and runs one unprivileged worker. Each frame is sent only after the preceding numeric reply has been replayed and committed. The wrapper checks both estimator calls and frame contents. A separate process checks the 1,630 returned numbers with the fixed operators, computes signed tetrahedral ratios, edge and normal bounds, depth and renderability, and scores the complete surface and clean image including occluded locations. No workspace predictions are read. Memory sampling sums cgroup anonymous, shared and kernel bytes every 40 ms and after replay. The 480 s watchdog covers the complete batch.

There are two execution checks, 90 frame checks and 150 accuracy checks across six metrics and 25 aggregation groups. All are mandatory. Unreached checks count as failures. Four extra private probes for input mutation, NaN, wrong shape and out-of-range coefficients each earned zero.

## Native Harbor 0.28.0 and manual controls

| Run | Pass | Fail | Reward | Worker seconds | Peak bytes | Verify seconds | Harbor exceptions |
|---|---:|---:|---:|---:|---:|---:|---:|""")
for k,r in zip(modes,results):
    c=r['counts']
    verify=f"{times[k[7:]]:.6f} | 0" if k.startswith('native-') else '— | —'
    emit(f"| {k} | {c['pass']} | {c['fail']} | {float(c['fail']==0)} | {r.get('worker_sec',0):.4f} | {r['peak_bytes']} | {verify} |")
emit(f"""
The 600 s verifier budget is {600/times['oracle']:.2f} times the native oracle verification interval. The standalone descriptor solver replaced the adapter and failed the fixed-source check before launch. The static solver performs robust similarity consensus with no deformation. The strong control adds incident-face descriptor unmixing and iteratively reweighted nonlinear least squares over pose, scale, modes, sensor bias and harmonic nuisance fields. It estimates compliance from the first two commitments and carries the mechanical state forward. The archived winner was verified against the recovered Round 0 edits and all 57 original records. It lacks the new load and memory coupling.

## Continuous limits

Each row uses the pooled score or the maximum group mean for that axis. Margins are percentages of the ceiling remaining. Full float64 comparisons and per-frame scores are in the JSON files beside this report's generator.

| Scope | Metric | Ceiling | Oracle | Strong | Round 0 winner | Oracle margin |
|---|---|---:|---:|---:|---:|---:|""")
for scope,start,end in [('Pooled',92,98),('Worst regime',98,134),('Worst patient',134,242)]:
    for offset in range(6):
        c=results[0]['cases'][start+offset]
        limit=c['limit']
        vals=[max(x['value'] for x in results[j]['cases'][start+offset:end:6]) for j in [0,5,6]]
        margin=1-vals[0]/limit
        assert margin>=.15
        emit(f"| {scope} | {c['name']} | {limit:.3f} | "+' | '.join(f'{x:.9f}' for x in vals)+f' | {margin:.2%} |')
emit("""
## Reproduction

From the benchmark root, build the task environment with tag `bmebench-b-bme-104-ieeetmi-landmark-free-preoperative:verify`. In `authoring/bme-104-ieeetmi-landmark-free-preoperative/b-controls/r1-blind/`, the scripts `controls.sh nop standalone-bypass static strong-competent-baseline archived` and `malformed.sh` run disposable offline containers. Invoke the scripts by path from the root. The native script `native.sh` replaces the two named verification jobs. Their trial records and rewards are under `synth/b-verify-jobs/`. Remove the manual image after replay.
""")
(a/'B-REPORT.md').write_text('\n'.join(lines))
(a/'B-STATUS.json').write_text(json.dumps(dict(status='ready_for_c',task_id=t,harbor_oracle_reward=1.,harbor_nop_reward=0.,oracle_verify_sec=times['oracle'],total_hidden_cases=242,wrong_controls_failed=4,independent_oracle_verified=True),indent=2)+'\n')
