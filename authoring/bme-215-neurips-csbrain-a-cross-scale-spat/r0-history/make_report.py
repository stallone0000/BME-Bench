from pathlib import Path
import json
from statistics import mean
import re
import ast

root=Path(__file__).resolve().parent
seed=json.loads((root/'seed_spec.json').read_text())
task=root.parent.parent/'tasks'/root.name
assert root.name==seed['task_id']
names='WDSBZ'
source=ast.parse((task/'tests/verify.py').read_text())
constants={obj.targets[0].id:ast.literal_eval(obj.value) for obj in source.body if isinstance(obj,ast.Assign) and obj.targets[0].id in ['AVG','LOW','HIGH','TIGHT']}
avg=constants['AVG']
low=constants['LOW']
high=constants['HIGH']
tight=constants['TIGHT']
def caps(i):
    return low if i in tight else high
def load(name,expected):
    s=(root/(name+'.log')).read_text()
    assert s.strip().endswith('reward '+expected),name
    if 'summary ' not in s:
        assert 'encoder mismatch' in s
        return None
    samples=[json.loads(x.split(' ',2)[2]) for x in s.splitlines() if x.startswith('case ')]
    summary=json.loads(re.search('summary (.+)',s)[1])
    assert len(samples)==10 and all(abs(mean(v)-a)<1e-12 for v,a in zip(zip(*samples),summary['mean']))
    duration=float(re.search('seconds (.+)',s)[1])
    peak=int(re.search('memory.peak (.+)',s)[1])
    assert peak<=3*1024**3
    return samples,summary['mean'],duration,peak
def misses(a,b):
    return ''.join(k for k,x,y in zip(names,a,b) if x>y)
def fmt(row):
    return ' / '.join(f'{x:.6f}' for x in row)
def head(actual,limit):
    percent=100*(1-actual/limit)
    assert 15<=percent<=24,(actual,limit,percent)
    return f'{percent:.2f}%'
out=[]
def add(line=''):
    out.append(line)
add("""# Round 0 engineering report

## Scope and fit

This is a CPU-only masked EEG restoration task inside the supplied PyTorch implementation. The published evaluation of learned downstream representations would require external data and extensive pretraining. The central signal and representation operators run from fixed calibration on the shared ARM64 base. No external weights, network or GPU are required. The phantom and compressed backup extend the research setting to archive recovery. They do not validate a medical device or reproduce the reported clinical accuracies. See PROVENANCE.md for evidence and the license caveat.

The 19 electrodes form five anatomical regions in the original pretraining topology. Each ten-second case mixes 32 oriented dipoles in an idealized homogeneous conductor. The spatial gain is proportional to the projection of source orientation on the displacement divided by cubed distance. It is centered and normalized by column. Source spectra, burst envelopes, common average reference and pre-reference ADC noise yield correlated data with time-varying power. The backup transmits 16 of 200 final coefficients per channel-second. It has Gaussian noise plus rare gross errors. Masks persist across patches and disproportionately affect one part of the montage. The independent run changes every draw of source innovations, ADC noise, packet noise and impulse locations and amplitudes while holding the ten calibrated instruments and lead-loss schedules fixed. Calibration pilots used seeds 9462 and 357921. After setting limits we used 78145093 for independent testing.

| Regime | Focus | Hz | Dropout bias | Missing per second |
|---|---|---:|---|---:|
| 0 | O1 | 10 | posterior | 11 |
| 1 | C3 | 21 | left | 12 |
| 2 | Fz | 3 | anterior | 11 |
| 3 | Cz | 13 | bilateral lateral | 12 |
| 4 | T4 | 7 | right | 12 |
| 5 | F7 | 31 | anterior | 12 |
| 6 | Pz | 6 | posterior | 12 |
| 7 | T3 | 16 | left | 13 |
| 8 | O2 | 2 | right | 12 |
| 9 | C4 | 39 | bilateral lateral | 12 |

## Critical execution path

The extraction retains the convolutional and spectral embedding, depthwise position encoding, multi-resolution temporal and spatial banks, cyclic regional representative mask, pooled regional descriptor, both grouped attention operators, feedforward residuals and projection. Recovery needs the actual nonlinear measurement. The archive side builds it from the pristine module with separate indexing logic in tests/reference.py, including unpadded time groups. The worker only receives measurements and conformance probes. The verifier checks forward and input-adjoint responses for four clip lengths, requires module calls during every recovery and independently regenerates the complete output packet. Clean waveform and backup targets remain in the verifier process. Tests run under the ordinary Harbor trust model, without an adversarial OS security boundary.

The reference fixes ordering of masks and outputs, temporal plane layout and invalid padding keys. It computes the conditional mean in the innovation domain with a matrix-free conjugate gradient solve and the visible common-average noise precision. The second stage uses the conditional covariance as an inverse-Hessian initialization inside a limited-memory quasi-Newton method, retaining dual innovations and primal displacements. Its robust objective uses derivatives through the two full encoder blocks. Every update is confined to the zero-sum missing-lead subspace. Direct selection preserves measured samples exactly. Dynamic detail, spectral magnitudes and bipolar contrasts penalize smooth interpolation. Overfitting the corrupted projection compromises the intact backup and waveform measurements.

## Oracle measurements

Harbor 0.28.0 accepted Task.is_valid_dir and Task construction. Manual runs used the required dev tag and the private run wrapper with two CPU quota, all four two-thread environment settings, no network, no GPU and 3 GiB memory and swap total. Internal PyTorch intra-op concurrency is one for predictable operation under contention. Only the public smoke fixture changed between the first and second measured runs, to ensure a gap at each time in its two-second example. The graded code and data are identical between repeats. The 600 s timeout is a guard. No timing rankings are used.

| Suite and run | Reward | Verify seconds | Timeout factor | Peak cgroup MiB |
|---|---:|---:|---:|---:|""")
dev,unseen=[load(k+'.1','1.0') for k in ['dev','unseen']]
for suite,first in zip(['dev','unseen'],[dev,unseen]):
    second=load(suite+'.2','1.0')
    assert first[:2]==second[:2]
    for run,(_,_,duration,peak) in enumerate([first,second],1):
        assert duration<120 and duration*4<600
        add(f'| {suite} {run} | 1.0 | {duration:.3f} | {600/duration:.2f}× | {peak/2**20:.2f} |')
add("""
An independent NumPy test recomputed the five metrics using label-based chains and an explicit complex Fourier matrix (a-controls/metric_check.py). All values agreed at relative tolerance 1e-11. Each repeated suite produced identical per-recording metrics. Headroom is 100 × (limit − error) / limit. W, S and B are normalized energy errors. D and Z are relative RMS errors. A and B below denote cap groups {0,2,3,6,8} and {1,4,5,7,9} for ceilings that differ between groups. Maxima use every applicable case.

| Axis | Scope | Limit | Dev | Margin | Unseen | Margin |
|---|---|---:|---:|---:|---:|---:|""")
for j,k in enumerate(names):
    for key,limit,idx in [('mean',avg[j],None)]+([('max A',low[j],tight),('max B',high[j],set(range(10))-tight)] if low[j]!=high[j] else [('max',high[j],range(10))]):
        values=[max(suite[0][i][j] for i in idx) if idx is not None else suite[1][j] for suite in [dev,unseen]]
        add(f'| {k} | {key} | {limit:.4f} | '+ ' | '.join(f'{x:.6f} | {head(x,limit)}' for x in values)+' |')
add("""
All four runs passed the four forward and adjoint checks at relative tolerance 3e-5 with exact zero masked derivatives. All ten recordings per run passed shape, float32, finite values, call-path coverage, exact visible data, absolute amplitude ≤ 1, absolute reference drift ≤ 1e-6 and packet agreement ≤ 3e-5. These are hard invariants with no percentage slack target. Per-recording rows and resource counters are retained in the matching private log files.

## Negative controls

Each control starts in a clean container. The first two are rejected before quantitative grading. The bypass executes a separate inverse solver and leaves the original encoder unchanged. The decoupled solver repairs the full encoder and uses a global Gaussian conditional estimate with sensor reference correction, without using the backup in recovery. The strong solver takes that same conditional estimate, models the residual spectrum from all calibrated bands with an ADC floor, and fits the corrupted packet through the repaired network with a heavy-tailed loss, a Gaussian innovation penalty and 80-iteration strong-Wolfe L-BFGS. It preserves visible data and the reference constraint. The principal difference from the oracle is its stationary marginal approximation for the innovation covariance.

| Control | Reward | Mean W / D / S / B / Z | Failed pooled axes or gate | Regimes failing ≥2 axes |
|---|---:|---|---|---:|""")
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
for control in controls:
    result=load(control,'0.0')
    if result is None:
        add(f'| {control} | 0.0 | — | encoder mismatch | — |')
        continue
    rows,means,_,_=result
    failed=[misses(row,caps(i)) for i,row in enumerate(rows)]
    count=sum(len(x)>=2 for x in failed)
    assert count>=4 and len(misses(means,avg))>=2
    add(f'| {control} | 0.0 | {fmt(means)} | {misses(means,avg)} | {count} |')
add("""
| Regime | Strong W / D / S / B / Z | Exceeded ceilings |
|---|---|---|""")
for i,row in enumerate(rows):
    add(f'| {i} | {fmt(row)} | {failed[i] or "none"} |')
add("""
The strong baseline spent 121.19 seconds in verification under load. It completed within the 600 s guard and failed on accuracy. The 120 s execution target applies to the oracle. The control results establish discrimination against these implementations only. A blind frontier-agent trial remains for independent review.

To repeat from this private directory, run `./run build`, then `./accept dev.1 dev.2 unseen.1 unseen.2 nop standalone_bypass decoupled_or_static strong_competent_baseline`. The alternate harness changes only the fixture seed in a disposable verifier copy. Run `./scan` for the public hash list and `python3 make_report.py` for consistency assertions and the final report. Remove the dev tag after testing.""")
(root/'A-REPORT.md').write_text('\n'.join(out)+'\n')
status=dict(status='ready_for_b',task_id=root.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['masked 19-lead EEG reconstruction','multiscale temporal and anatomical convolution','regional and inter-window attention','time-varying dipole fields and common-average sensor noise','robust nonlinear telemetry inversion'],wrong_controls_failed=4,strong_baseline_failed_regimes=count)
(root/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
