from handoff import *
s=json.loads((a/'seed_spec.json').read_text())
ev=a/'final'
code=(t/'tests/check.py').read_text()
def parse(k):
    line=next(l for l in code.splitlines() if l.startswith(k+' = '))
    return ast.literal_eval(line.split('np.array(')[1][:-1])
pool,worst=map(parse,['POOL','WORST'])
cols=['Gap','Fault','Intact','Clock','Shape','Trust']
def read(k):
    lines=((a/'evidence' if k=='recheck' else ev)/('cv'+k if k in runs else k)).read_text().splitlines()
    out={l.rsplit(' ',6)[0]:list(map(float,l.split()[-6:])) for l in lines if l.startswith(('mean ','worst ','route '))}
    return out, float(lines[-2]),int(lines[-1]),float(lines[-3].split()[1]) if out else None
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
runs=['dev1','dev2','unseen1','unseen2']
d={k:read(k) for k in controls+runs}
assert all(d[k][1]==1 for k in runs)
assert all(d[k][1]==0 for k in controls)
assert d['dev1'][0]==d['dev2'][0] and d['unseen1'][0]==d['unseen2'][0]
def failures(x,limits):
    return [c for c,y,z in zip(cols,x,limits) if y>z]
def table(rows):
    return '\n'.join('| '+' | '.join(map(str,row))+' |' for row in [rows[0],['---']*len(rows[0])]+rows[1:])+'\n'
def pct(y,z):return 100*(z-y)/z
def compact(x):return ', '.join(f'{v:.7f}' for v in x)
r='''# Role A engineering report

## Benchmark and integration

This T01_BSP task tests offline EEG reconstruction under packet loss, contact degradation and asynchronous acquisition. The 12 regimes span 24 and 32 electrodes at 256 and 512 Hz. Each has two independently drawn head models with 32 four-second windows each. The simulator sums oriented equivalent dipole fields on a dome with local activity, colored backgrounds, modulated rhythms and spindle-like transients. After a synchronized block the satellite rows restart with independent fractional delays. Noise, attenuation, transient and sustained contamination and bursts of packet loss then act in recorder coordinates. No clinical interpretation or real patient data are implied.

The verifier calls the extracted raw masking operator and the submitted Mixer.restore. Its immutable front end transforms zero-filled windows, evaluates the upstream normalized log RMS, energy entropy and log kurtosis, applies a frozen patchwise softmax network and grouped temporal filters and merges four streams into one. The shared decoder extension receives those tokens. The grader independently compiles the checked prefix and computes clean and restored fold targets for Shape. The frozen prefix and untouched starter checks reject a disconnected side implementation. The forward model and adaptation boundaries are documented in PROVENANCE.md. This is a test of the wavelet front end and dual reconstruction task, with no claim of full-model replication.

The private verify_extraction.py streams the original class from the read-only checkout into the ARM64 container. It loads the frozen parameters into that class and compares its output on identical bands to the extracted module. Maximum absolute differences were 0.0 for 24 channels at 256 Hz and 0.0 for 32 channels at 512 Hz (final/upstream-parity). The anonymous starter exactly matches extract.py output. Harbor's local Task loader parsed the task metadata successfully. Validation used direct Docker runs.

The reference uses the folded activity and spectral noise floor to initialize robust spatial estimation. It alternates weighted covariance fitting with leverage corrections, infers restart delays from leave-one-out spatial predictions, refines timing below one sample and translates both observations and confidence to the master clock. Separate support-aware edge solves and frequency-dependent shrinkage trade local waveform detail against transfer of artifacts. It maps the restoration back to the measurement clock to assess original contact quality.

## Dual locks

Headroom is 100 × (limit − measured error) / limit. Worst means maximum of the twelve regime means in that column. Every hard check applies per call. Unavailable reliability and known synchronous delays must be exactly zero, reliability is in [0,1], delays are within the declared support and potentials lie in [−10,10]. Outputs must be finite and correctly shaped. These discrete checks pass in all four oracle runs and have no percentage slack.

'''
rows=[['Axis','Lock','Limit','Dev','Margin','Independent','Margin']]
margins=[]
for i,col in enumerate(cols):
    for lock,lim in [('mean',pool),('worst',worst)]:
        row=[col,lock,lim[i]]
        for n in ('dev1','unseen1'):
            val=d[n][0][lock][i]
            margin=pct(val,lim[i])
            margins.append(margin)
            row.extend([f'{val:.8f}',f'{margin:.2f}%'])
        rows.append(row)
r+=table(rows)
print(table(rows))
r+='''
## Reproduction

The private run wrapper uses the required dev tag built from environment, two CPUs, the four thread caps set to two, no network and a 3 GiB cgroup. Run `./run oracle` and `./run oracle 25987132` after rebuilding. The first runs the actual test.sh. The other calls the identical evaluator with a new root seed and writes its Boolean result. Both install the reference via solve.sh in fresh disposable containers. Repeats matched all reported regime values and aggregate scores. No training, checkpoints or GPU are used.

An earlier fixed eigenvalue cutoff failed trust on seed 67021193. The replacement compares three candidate model orders through robust leave-one-electrode-out prediction on both the calibration block and aligned measurements. The rejected version and runs are retained for audit. The post-fix independent suite uses 25987132, separate from calibration, development and that diagnostic seed. Seed 54297614 was also used to assess variability after the repair. We tightened limits after the estimator improved. No solver or simulator changes were made after setting these final thresholds.

'''
rows=[['Suite','Reward','Evaluator seconds','Peak cgroup GiB','600 s / runtime']]
for k in runs+['recheck']:
    _,reward,mem,sec=read(k)
    rows.append([k,reward,sec,f'{mem/2**30:.3f}',f'{600/sec:.1f}×'])
    assert mem<3*2**30 and sec<120
r+=table(rows)
r+='''
The time measurement covers generation, submissions, representation evaluation and metric reduction inside evaluate(), excluding interpreter startup and imports. Cgroup memory.peak covers the whole container including the scoring process. VRAM is zero. See final/ and evidence/ for the raw logs. The 500 s worker timeout is subordinate to Harbor's 600 s verifier timeout.

## Wrong controls

Each control is installed by its own solve.sh. The no-op leaves the original workspace alone. The external approach installs a callable robust spatial completion outside the required class. The static approach uses low-pass filtering, pairwise covariance and fixed ridge reconstruction on the nominal clock. The strongest solver uses calibration, robust PCA completion with iterative reweighting and shrinkage, normalized correlation and parabolic sub-sample lag estimates, edge correction from adjacent contacts, and residual-based trust. It can outperform the reference on gap, fault and shape. Its errors in intact satellite signals and contact quality remain too high. The earlier, synchronous-only prototype was discarded when the competent control passed.

'''
rows=[['Control','Reward','Pooled failures','Failed regimes','At least two failed axes']]
for k in controls:
    x,reward,mem,sec=d[k]
    if x:
        bad={i:failures(x[f'route {i}'],worst) for i in range(12)}
        multi=sum(len(v)>=2 for v in bad.values())
        count=sum(bool(v) for v in bad.values())
        rows.append([k,reward,', '.join(failures(x['mean'],pool)),count,multi])
    else:
        rows.append([k,reward,'Starter gate','N/A','N/A'])
assert multi>=4 and len(failures(x['mean'],pool))>=2
r+=table(rows)
r+='\nControl means in the same column order as the public contract.\n\n'
r+=table([['Control']+cols]+[[k]+d[k][0]['mean'] for k in controls[2:]])
r+='\nStrong control detail by zero-based regime.\n\n'
r+=table([['ID']+cols+['Misses']]+[[i]+x[f'route {i}']+[', '.join(bad[i]) or 'Pass'] for i in range(12)])
r+='''
## Contract review

The interface specifies units, sign and numeric ranges, channel-major token order, synchronous prefix, satellite row cutoff, fractional interpolation, endpoint replication, zero-filled losses, analysis and synthesis boundaries, independent windows, offline access, exact quality targets, eligible lag pairs and reduction order. All comparisons are inclusive and there is no choice of label at ties. The closed form for the frozen representation supplies no solution for recovering latent voltages, delays or contact faults.

Difficulty evidence is from mechanical controls. There was no live frontier-model trial or clinical validation. The metadata venue discrepancy is recorded in PROVENANCE.md. The CPU-only option was selected after local verification.
'''
(a/'A-REPORT.md').write_text(r)
print('margin range',min(margins),max(margins))
assert min(margins)>=15 and max(margins)<=24
status=dict(status='ready_for_b',task_id=a.name,subdomain='T01_BSP',stack='neuro-signal',gpu_required=False,repo_url=s['repo_url'],commit_sha=s['head_sha'],real_system_mechanisms=['Multichannel volume conduction and fractional restart-delay inference','Raw patch masking and dynamic wavelet synthesis','Dual EEG waveform and normalized token reconstruction','Contact reliability under structured interference'],wrong_controls_failed=4,strong_baseline_failed_regimes=count)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
