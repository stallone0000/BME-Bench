from pathlib import Path
import json
a=Path(__file__).resolve().parent
seed=json.loads((a/'seed_spec.json').read_text())
axes=['Voltage','Slope','Rhythm','Local peak','Representation']
pool=[98,47,38,265,25.5]
cap=[130,61,51,358,33]
def read(name):
    lines=[l.split() for l in (a/(name+'.log')).read_text().splitlines()]
    return {v[0]:v[1:] for v in lines if v and v[0] in [str(i) for i in range(12)]+['reward','peak_bytes','elapsed_ns','pooled','worst']}
def numbers(row):
    return [1e6*float(x) for x in row[:5]]
def margins(row,limits):
    return [100*(1-x/m) for x,m in zip(numbers(row),limits)]
def duration(d):
    return int(d['elapsed_ns'][0])/1e9
def mib(d):
    return int(d['peak_bytes'][0])/2**20
out=['''# Role A report • T07_NRE

## System

The task extends the frozen patch front end of a real EEG representation model with a receiver. A seeded phantom drives 19 electrodes at 200 Hz. Each regime has three independent four-second epochs. Quasi-static dipoles project modulated oscillators, colored background and transient deflections onto a curved cap. Artifact-free targets have a defined epoch passband. One stream loses 40% of its samples. The second carries partial noisy multiscale measurements of a smoothed waveform with unflagged, correlated packet faults. This is a reconstruction benchmark on phantoms. It makes no clinical performance claim.

The mandatory path executes the supplied convolutions, spectral projection and learned offsets at all three scales for measurement. The real six-layer temporal and spatial attention encoder and time/magnitude/phase weighting network run on clean and restored data during grading. Both streams must agree with the same waveform. Smoothing the estimate can protect slow rhythms while suppressing deflections and corrupting the slope and latent responses. Amplifying high frequencies can instead magnify packet faults.

The method in backbone.py is the only receiver entry point. The solver installs its inverse inside that class. It eliminates intact samples and Fourier stopband constraints jointly over each four-second lead. A smooth constrained initialization precedes successive robust linearizations of the temporal and spectral branches, including their normalizations. The filter couples adjacent patches. The final information matrices combine all three scales and share the one-second fault budget. No fitted parameters, offline lookup table or seed-specific branch is used. Five analytic Jacobian rows per scale agreed with automatic differentiation within 2.24e-7 absolute error. See derivative.log.

The verifier checks hashes of the frozen code prefix, loader, parameter bytes and layout. It computes targets in a separate interpreter from the submitted receiver and accepts fixed-size float32 samples. It checks exactly preserved finite entries, finite outputs, peak magnitude at most 12, and required dimensions. There are 12 calls, 36 epochs and 218,880 missing scalar values per suite. Every discrete check must pass on every call. The benchmark assumes a rule-following receiver. Same-container process separation is not a hostile-code sandbox.

## Locked scores

The development seed is 4141. The new independent seed is '''+(a/'heldout-seed').read_text().strip()+'''. Only the generator seed differs in heldout/verify.py. Phantom sources, erasures and side corruption are redrawn. Each regime keeps its firmware and acquisition settings. Rows below use millionths of native metric units. Individual ceilings apply after dividing each regime error by its published noise factor. Worst means the largest such value. Headroom is 100 times (limit minus value) divided by limit.

| Lock | Metric | Ceiling | Dev | Dev margin | Held out | Held out margin |
|---|---|---:|---:|---:|---:|---:|''']
oracle=[]
for suite in ('dev','heldout'):
    runs=[read(f'oracle-{suite}-{i}') for i in (6,7)]
    assert all(d['reward']==['1.0'] and duration(d)<120 and mib(d)<3072 for d in runs)
    assert all(runs[0][k]==runs[1][k] for k in ['pooled','worst']+[str(i) for i in range(12)])
    oracle.extend(runs)
for lock,limits in [('pooled',pool),('worst',cap)]:
    for i,metric in enumerate(axes):
        row=f'| {lock} | {metric} | {limits[i]} |'
        for d in oracle[::2]:
            m=margins(d[lock],limits)[i]
            assert 15<=m<=24,(metric,m)
            row+=f' {numbers(d[lock])[i]:.3f} | {m:.2f}% |'
        out.append(row)
out.append('''
## ARM64 execution

CPU inference uses the authorized neuro-signal base. No GPU or additional packages are required. The gate script uses docker run --rm with the network disabled, two CPUs and a three GiB hard limit. These are direct Docker executions of the Harbor scripts. The wall time covers test.sh and the peak is cgroup memory.peak for the container. Repeated outputs matched byte for byte on all 12 calls on each suite, including metrics and reconstruction hashes.

| Run | Reward | Seconds | Peak MiB | Timeout ratio |
|---|---:|---:|---:|---:|''')
for name,d in zip(['Dev 1','Dev 2','Held out 1','Held out 2'],oracle):
    out.append(f'| {name} | 1.0 | {duration(d):.3f} | {mib(d):.2f} | {600/duration(d):.2f}× |')
out.append('''
## Controls

The standalone control installs the full numerical baseline independently and leaves the upstream receiver untouched. The static control performs stationary Gaussian interpolation with the known passband. The strong control uses an exact Fourier null space, a conditional smoothness prior, whitening by the restricted filter Gram matrix, full upstream autodifferentiation and six graduated packet-robust L-BFGS fits with strong Wolfe search and up to 420 iterations. It uses both precision levels and every scale. The controls are in a-controls/. Results below are from the final image. Earlier experiments under calibration/ are superseded.

| Control | Reward | Seconds | Peak MiB | Pooled failures | Regimes failing at least two axes |
|---|---:|---:|---:|---:|---:|''')
for name in ('nop','standalone_bypass','decoupled_or_static','strong_competent_baseline'):
    d=read(name+'-dev-6')
    assert d['reward']==['0.0']
    if 'pooled' in d:
        npool=sum(x>v for x,v in zip(numbers(d['pooled']),pool))
        counts=[sum(x/float(d[str(i)][5])>v for x,v in zip(numbers(d[str(i)]),cap)) for i in range(12)]
        nbad=sum(n>=2 for n in counts)
        result=f'{npool}/5 | {nbad}/12'
    else:
        result='Receiver absent | No valid output'
    out.append(f'| {name} | 0.0 | {duration(d):.3f} | {mib(d):.2f} | {result} |')
assert npool>=2 and nbad>=4
out.append('''
### Strong control by regime

Individual errors below are noise-adjusted, in millionths. The pooled row is unadjusted. Regime indices match tests/phantom.py. Full floating-point numbers and hashes are in the corresponding run logs.

| Regime | Voltage | Slope | Rhythm | Local peak | Representation | Failed axes |
|---|---:|---:|---:|---:|---:|---:|''')
for i in list(map(str,range(12)))+['pooled']:
    factor=1 if i=='pooled' else float(d[i][5])
    fail=npool if i=='pooled' else counts[int(i)]
    out.append(f'| {i} | '+' | '.join(f'{x/factor:.3f}' for x in numbers(d[i]))+f' | {fail} |')
out.append('''
The original single-precision-level design was too forgiving. Adding interrupted feature packets, filtering and precision differences made the waveform inverse depend on both accurate feature derivatives and robust support estimation. A preliminary regime normalization had inadequate headroom on one firmware. The final calibration changed the high-precision telemetry floor and reset both locks before the independent seed draw. No actual frontier-agent trial was run. The strong numerical control is a measured proxy for difficulty.

Run numbers 6 and 7 are the final gate logs. The public inventory is in PUBLIC-HANDOFF.md and source details are in PROVENANCE.md.''')
(a/'A-REPORT.md').write_text('\n'.join(out)+'\n')
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['19-lead EEG packet recovery','multiscale convolution and Fourier measurements','time and channel attention with signal-dependent scale weights','band-limited robust nonlinear inversion'],wrong_controls_failed=4,strong_baseline_failed_regimes=nbad)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
