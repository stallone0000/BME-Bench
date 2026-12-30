from pathlib import Path
import json
seed=json.loads(Path('seed_spec.json').read_text())
id=seed['task_id']
r=Path('results')
names=['Lost waveform','Received waveform','Power','Activation','Companion']
caps=[[.070,.058,.052,.0248,.625],[.091,.0765,.0685,.033,.69]]
regimes=[16,14,15,16,12,14,16,15,14,13,15,16]
runs=['dev','unseen','holdout']
def lines(key):
    return (r/(key+'.log')).read_text().splitlines()
def row(k,ind):
    return [float(x) for x in lines(k)[ind].split()[1:]]
def margins(a,b):
    return [100*(1-x/y) for x,y in zip(a,b)]
def score(k):
    return float(lines(k)[-2])
def violations(k):
    for i,n in enumerate(regimes):
        vals=row(k,i)
        yield [nm for nm,x,y,j in zip(names,vals,caps[1],range(5)) if x*((n-5)/9 if j<4 else 1)>y]
def num(k):
    return sum(len(v)>=2 for v in violations(k))
strong='strong_competent_baseline'
controls=['nop','standalone_bypass','decoupled_or_static',strong]
out=['''# Role A engineering and calibration report

## System boundary

The task extends the official single-model implementation of masked multichannel EMG reconstruction. See PROVENANCE.md for the paper mapping and source pin. In the current receiver, 16 channels at 2 kHz are split into 160 channel-specific 10 ms patches per 100 ms frame. The shared projection, mask token, channel embeddings, synchronized rotary attention, padding handling, residual blocks, normalization and reconstruction head all execute. The two-block, 40,820-parameter device uses coefficients learned privately on synthetic traces with the paper's two-part loss. train.py records the fixed seeds and schedule. The public coefficient file is a flat numeric vector. Verification never trains.

The telemetry extension models delivery of some raw EMG and a separate projection of the edge reconstruction. It uses a calibrated linear superposition of five stochastic forearm drives, electrode-dependent fractional delays, movement pickup and oscillatory mains pickup. Nonstationary poles and innovations, pad counts, contact masks and independent radio gaps change the inverse problem. The clean targets exclude both pickup fields. This phantom tests algorithmic reconstruction under specified calibration. It does not establish clinical performance or reproduce the original dataset results.

## Critical execution path and independent checks

* The only entry point is Receiver.recover in the cleaned model file. Hashes protect its frozen prefix, device transfer and parameters. Unmodified source fails before inference. The scorer loads the checked prefix separately and makes the observations with it. Two workers receive only observations and calibration over pipes. They return fixed-size binary source arrays. The scorer recomputes physical outputs, companion response and all scores. Full forward and patch embedding hooks check actual device use and the work budget. This is process separation for scoring, not a security sandbox against a malicious container administrator.
* parity.py loaded identical weights into the pinned original class from a read-only mount and the cleaned device. For paired masked frames at 12, 14 and 16 channels, maximum absolute differences in outputs and input gradients were exactly zero. See results/parity.txt. audit.py checked independent NumPy convolution against both transfers, masks and analytically scaled waveform, power and activation errors on 288 frames. See results/audit.txt.
* The oracle builds the sparse delayed forward matrix, time-varying AR precision and raw likelihood. It centers at the raw conditional mean. Four stages progressively increase confidence in the companion. Each stage derives local curvature from a patch Jacobian with attention residuals held fixed. A banded Cholesky change of variables handles the resulting short-range couplings. The objective and gradient always use the full network including inter-token attention. Recomputing the metric prevents the local approximation from fixing the final solution.
* The model and oracle were fixed before the independent stress seed. Per-regime guard calibration was refined after a first stress run. We then froze all limits and drew a further independent holdout. All suites use the same 12 regimes and eight frames per regime. Every draw includes new geometry, source realizations, masks, projection and noise. Development seed 613388, stress 37216413, post-freeze holdout 52969057. The two private stress wrappers replace only the seed and adjust the temporary verifier path.

## Dual lock

Relative margins are 100 × (limit − value) / limit. Pooled quantities are arithmetic means of window scores. For the second lock, the table shows the largest regime mean after scaling the first four values by (active channels − 5)/9. This is equivalent to the public per-array limits. Each cell gives value and percentage headroom.

| Lock | Axis | Limit | Development | Stress | Post-freeze |
|---|---|---:|---:|---:|---:|''']
for i,lock in enumerate(['Pool','Regime maximum']):
    for j,nm in enumerate(names):
        limit=caps[i][j]
        cells=[]
        for k in runs:
            x=row(k+'1',12+i)[j]
            cells.append(f'{x:.6f} ({100*(1-x/limit):.2f}%)')
        out.append(f'| {lock} | {nm} | {limit} | '+' | '.join(cells)+' |')
out += ['''
The finite shape, exact padded zeros and non-bypass checks are pass/fail. The 2 mV rail is a hard physical safeguard. Its slack is independent of the five optimization targets.

| Suite | Peak embedded windows / 256 | Peak raw RMS / 1.25 | Absolute peak mV / 2 |
|---|---:|---:|---:|''']
for k in runs:
    vals=row(k+'1',14)
    out.append('| '+k+' | '+' | '.join(f'{x:.6g} ({h:.2f}%)' for x,h in zip(vals,margins(vals,[256,1.25,2])))+' |')
out+=['''
## Controls

All controls are executable installers in a-controls. The bypass installs a separate, runnable AR smoother. The static version uses the same calibrated sparse smoother, one model response, a bank-transpose correction in missing regions and a physical reprojection. The strong baseline uses the correct joint nonlinear likelihood, the exact AR and raw conditional mean and precision, full banded whitening, autodifferentiated attention and line-searched L-BFGS with 18 history vectors and up to 240 iterations. It satisfies the interface, budget and physical guards. Both numerical controls were scored through all 96 windows.

| Control | Reward | Lost | Received | Power | Activation | Companion | Regimes failing ≥2 limits |
|---|---:|---:|---:|---:|---:|---:|---:|''']
for k in controls:
    assert score(k)==0
    cells=(['—']*6 if k in controls[:2] else [f'{x:.8f}' for x in row(k,12)]+[str(num(k))])
    out.append('| '+k+' | 0.0 | '+' | '.join(cells)+' |')
out+=['','The two unmodified-entry controls were rejected at the integration check. Strong baseline violations by regime follow.','',
      '| Regime | Missed ceilings |','|---|---|']
for line,fail in zip(lines(strong),violations(strong)):
    out.append('| '+line.split()[0]+' | '+', '.join(fail)+' |')
assert num(strong)>=4
out+=['','## Docker evidence','',
      f'Built bmebench-a-{id}:dev from the authorized ARM64 base. check.sh and holdout-check.sh use fresh network-disabled containers, --rm, two CPUs, a 3 GiB memory and swap ceiling, and no GPU. All repetitions invoke solution/solve.sh. Metrics, maxima and physical checks match exactly within each pair. Full precision logs and cgroup peaks are in results/. The timeout ratio uses whole Docker invocation time in seconds from results/durations, including launch and teardown.','',
      '| Run | Reward | Seconds | 600 s ratio | Cgroup peak MiB |','|---|---:|---:|---:|---:|']
seconds={line.split()[0]:int(line.split()[1]) for line in (r/'durations').read_text().splitlines()}
for k in runs:
    assert lines(k+'1')[:15]==lines(k+'2')[:15]
    for j in '12':
        key=k+j
        assert score(key)==1 and seconds[key]<=120 and int(lines(key)[-1])<=3*2**30
        out.append(f'| {key} | 1.0 | {seconds[key]} | {600/seconds[key]:.2f}× | {int(lines(key)[-1])/2**20:.1f} |')
Path('A-REPORT.md').write_text('\n'.join(out)+'\n')
