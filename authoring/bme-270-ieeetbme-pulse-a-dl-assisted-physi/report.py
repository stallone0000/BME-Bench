from summary import *
from independent import seed
from io import StringIO
from contextlib import redirect_stdout
import math

runs=['dev1','dev2','fresh1','fresh2']
controls=['nop','standalone_bypass','decoupled_or_static','global_laplacian','strong_competent_baseline']
out=StringIO()

def scores(r,lock):
    return [r['sla'][key][lock] for key in limits]

def timing(name):
    lines=(d/'repair'/name/'run.log').read_text().strip().splitlines()
    start,stop=map(float,lines[-2].split())
    return stop-start, int(lines[-1])/2**20

def margins(r):
    return [v[lock+'_headroom_pct'] for v in r['sla'].values() for lock in ('pooled','worst')]

def vector(values):
    return ' / '.join(f'{v:.6f}' if math.isfinite(v) else '∞' for v in values)

def misses(r):
    return {name:[key for key,(_,w) in limits.items() if f['mean_metrics'][key]>w]
            for name,f in r['families'].items() if name.startswith('R')}

def equality(first,second):
    a,b=read(first),read(second)
    assert a['sla']==b['sla'] and a['families']==b['families']
    assert [c['metrics'] for c in a['cases'] if 'metrics' in c]==[c['metrics'] for c in b['cases'] if 'metrics' in c]

for name in runs+controls:
    r=read(name)
    assert r['reward']==float(name in runs)
    assert r['counts']['total']==139
    for key,(p,w) in limits.items():
        assert r['sla'][key]['pooled_limit']==p and r['sla'][key]['worst_limit']==w
    if name in runs:
        assert r['counts']['pass']==139
        assert timing(name)[0]<=120 and timing(name)[1]<3072
        assert 15<=min(margins(r)) and max(margins(r))<=24
equality('dev1','dev2')
equality('fresh1','fresh2')
equality('fresh1','timing/initial')
primary=read(controls[-1])
failed=sum(len(keys)>=2 for keys in misses(primary).values())
assert failed>=4
assert all(c['passed'] for c in primary['cases'][:129])

with redirect_stdout(out):
    print('''# Role A repair verification

## System and source checks

Each record pairs a historical 490-node epicardial sock recording with noisy, simultaneous 192-lead torso voltages. The verifier uses 17 experimental canine beats and eight precomputed boundary-element operators across four geometries. The repeat beat and clean torso signal are hidden. Signal and conductor changes, colored noise, drift, common mode, spikes, bursts and unflagged electrode failures overlap. Generalization here concerns phantom draws from this preparation library. No clinical validity is inferred.

A separate extraction from a read-only mount of the pinned source repository reproduced all 26 numeric inputs within 1e−12 relative and absolute tolerances. The private proof.py compares the ASTs of DFBlock, normalize_by_axis and denormalize with the pinned upstream files after removal of docstrings. The starter engine and both immutable prefixes pass their original hash checks. Runtime instrumentation observes one conditioning call, three analytical updates, one normalization, one denormalization, one forward and one restoration per reconstruction. That gives 360 upstream fidelity updates on the 120 scored beats, excluding probes. The first two determine the only measurement available to the prior. The third reconciles the estimated waveform with conditioned sensor data. Neural weights are absent from the source distribution. The replacement prior uses the supplied recording and deterministic estimation on the current beat.

## Repair

* A zero affine span returns a finite zero array before inversion. Both endpoint lengths produce exact zero fields in the zero-record probes.
* Spatial median subtraction precedes quiet-end medians at their actual clock centers. A fitted common component absorbs residual reference offsets. Curvature-based lead precision, leverage-adjusted clipping and persistent residual weights limit channel failures. A cosine-domain second-difference penalty smooths weak modes more strongly. The corrected signal is centered with exact quiet ends.
* In observable modes the prior inverts the response of both analytical steps. A coarse shift and dilation grid fits the optimal gain at each candidate. Two stages of gradient-based refinement estimate regional delays and gains under an inverse covariance penalty and a smooth nonlinear clock. The residual slope term reduces bias from slowly varying morphology. Cubic resampling and a temporally smoothed graph-regularized residual update recover waveform detail. Bounded caches hold fixed geometry, residual and operator factors keyed by the full coordinate and matrix bytes. No recording-dependent estimate is shared.

The per-sample common-mode regression, nonzero-low zero-span probe and spectral round trip are in regression.py. The largest conditioning change from an added common waveform was below 3e−14 mV over five probes. Both starter and repaired smoke checks passed.

## Calibration and independent checks

The initial repair passed all 139 original checks while leaving 42–56% headroom. Inspection of high-leverage loose leads motivated the additional curvature precision estimate. This lowered the original development worst forward loss from 0.02076 to 0.01591. The first independent pilot (1852270983) passed all checks but left 31.1% worst-slope headroom. It became calibration data. Emphasizing residual derivatives and broad spatial modes reduced development slope loss from 0.240 to 0.189 and activation error from 0.436 to 0.334 ms. The limits were tightened to reflect the stronger solver. A subsequent 120-beat calibration run (3049376849) passed 139/139 but left only 14.3% worst temporal margin at 0.145. The next pilot (1101730248) also passed but worst slope and spatial margins were 11.9% and 25.2%. Both draws are retained as calibration runs. The published worst limits account for this variation.
 
Concurrent pilots took 165–179 s during heavy host contention, compared with 78–80 s in earlier checks. The cached operator alone was insufficient under that load. The final registration estimates timing on the leading 15 modes and starts on a three-sample grid. It refines on the original clock. The residual update uses the wider observable subspace. The independent draw was run after freezing these changes. A calibration run with seed 682839087 left up to 27.9% headroom. Only ceilings were tightened after this pilot. The next independent base was chosen before verification, with both solver and thresholds frozen. A first timing run on that base recorded 117.6 s in the verifier and 121.6 s including the shell and aggregation. Its complete score vector is saved in repair/timing/initial. The verification repeats use the same two-CPU quota. Wall times reflect shared host contention.

''')
    print(f'The independent base is the first 32 bits of the SHA-256 digest of the version label in independent.py. The production generator starts at 731000 and the independent draw starts at {seed}. Each adds 100 times the zero-based regime index plus the record index. Only the seed changes in the temporary container copy. All 12 regimes retain ten beats each. The published ceilings and the verifier constants agree. Fixture code, historical arrays, loss formulas, aggregation and all hard checks are unchanged. Each ceiling is stricter than the one reviewed by Role B.')
    print('''
Headroom is 100 × (1 − observed / ceiling). Worst means the largest of the twelve regime means for each loss. Acceptance uses unrounded scores. Every per-record metric, regime mean and aggregate agreed exactly across two consecutive runs of each suite.

| Loss | Comparison | Ceiling | Development | Margin | Independent | Margin |
|---|---|---:|---:|---:|---:|---:|''')
    for key in limits:
        for lock in ('pooled','worst'):
            x,y=[read(n)['sla'][key] for n in ('dev1','fresh1')]
            print(f"| {key} | {lock} | {x[lock+'_limit']} | {x[lock]:.7f} | {x[lock+'_headroom_pct']:.2f}% | {y[lock]:.7f} | {y[lock+'_headroom_pct']:.2f}% |")
    print('''
Each run passed all four integration checks, five invariant checks, 120 voltage and shape checks and ten numerical comparisons. Discrete checks have no percentage margin. Voltage limits are 100 mV absolute and 1e−8 mV absolute column mean. Both process-order and interface-isolation probes reported zero difference. Wall time covers the complete test.sh invocation. Cgroup peak includes verifier data and the worker. The two-CPU container uses the mandated library limits. The verifier observed one Torch thread and up to four OS threads. During the independent run, direct worker samples showed only two threads accumulating CPU ticks. The two remaining pool threads stayed at two and zero ticks respectively (repair/thread-sample.log).

| Run | Passed | Reward | Wall s | Worker peak MiB | Cgroup peak MiB | 600 s multiple |
|---|---:|---:|---:|---:|---:|---:|''')
    for name in runs+controls:
        r=read(name)
        sec,mem=timing(name)
        print(f"| {name} | {r['counts']['pass']}/139 | {r['reward']} | {sec:.2f} | {r['peak_rss_mib']:.1f} | {mem:.1f} | {600/sec:.2f}× |")
    print('''
## Control discrimination

Vectors are temporal relative error, spatial distance, slope error, activation MAE in ms and forward error. A failed validity check makes metrics infinite under the supplied verifier. The last column counts regime means beyond two or more separate worst limits, restricted to valid reconstructions.

| Candidate | Pooled | Worst | Regimes |
|---|---|---|---:|''')
    for name in controls:
        r=read(name)
        count=sum(len(keys)>=2 for keys in misses(r).values()) if all(map(math.isfinite,scores(r,'pooled'))) else 'invalid'
        print(f"| {name} | {vector(scores(r,'pooled'))} | {vector(scores(r,'worst'))} | {count} |")
    print('''
The untouched workspace serves as nop. The standalone implementation uses a reference-centered ridge inverse with temporal smoothing and triggers the fixed engine and pipeline checks. The static prior uses the repaired conditioning and all fixed analytical steps with an unregistered historical beat. The extra global alignment control replays Role B’s cubic shift, dilation and gain search with robust projection and a graph Laplacian correction. Its geometry and operator cache keys use complete array bytes.

The primary strong control uses the same repaired conditioning, multistart robust nonlinear global registration, and spatially correlated delay and gain estimation by multiscale Gauss–Newton with line search. It passes all structural, edge, budget and validity checks. Below are its mean losses and the separate worst limits it misses.

| Regime | Strong baseline | Missed limits |
|---|---|---|''')
    for name,keys in misses(primary).items():
        v=primary['families'][name]['mean_metrics']
        print(f"| {name} | {vector(v.values())} | {', '.join(keys) or 'none'} |")
    print('''
## Reproduction

Run rerun.sh in the authoring directory on the shared ARM64 host. It builds the authorized tag, runs isolated CPU containers with networking disabled, two CPUs, four thread settings of two, a 3 GiB memory cap and automatic removal, then checks the manifest and removes the dev image. Each result and full score table is retained under repair/<run>/results.json with reward.txt and run.log. The verifier runs in the main container. No frontier-agent solve trial was run.''')
(d/'A-REPORT.md').write_text(out.getvalue())
s=json.loads((d/'seed_spec.json').read_text())
status=dict(status='ready_for_b',task_id=d.name,subdomain=s['subdomain'],stack=s['stack'],gpu_required=False,
            repo_url=s['repo_url'],commit_sha=s['head_sha'],
            real_system_mechanisms=['Boundary-element torso transport with time-varying conductor mismatch',
                'Robust common-mode and multilead correction','Split analytical ECG inversion and regional repeat-beat registration',
                'Graph-regularized morphology correction','Activation and clean forward evaluation'],
            wrong_controls_failed=len(controls),strong_baseline_failed_regimes=failed)
(d/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
print(status)
