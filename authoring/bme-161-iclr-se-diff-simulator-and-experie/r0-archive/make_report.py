from check_results import *
seed=json.loads((base/'seed_spec.json').read_text())
pool,peak=thresholds()
names=['dev1','dev2','fresh1','fresh2','nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
runs={n:results(n) for n in names}
oracle=[runs[n] for n in names[:4]]
dev,_,fresh,_=oracle
for k,v in runs.items():
    ok=k in names[:4]
    assert v['reward']==float(ok) and v['peak_bytes']<=3*2**30
    if ok:
        assert v['passed'] and v['elapsed_ns']<=120e9
        for metric,limit in [('pool',pool),('worst',peak)]:
            assert all(15<=x<=24 for x in margins(v[metric],limit)),(k,metric,margins(v[metric],limit))
for q in [0,2]:
    assert all(oracle[q][k]==oracle[q+1][k] for k in ['pool','worst','regimes'])
strong=runs[names[-1]]
misses=failures(strong,peak)
count=sum(len(x)>=2 for x in misses)
assert count>=4 and len(failures(dict(strong,regimes=[strong['pool']]),pool)[0])>=2
blind=results('blind1')
again=results('blind2')
for key,limit in [('pool',pool),('worst',peak)]:
    assert all(15<=v<=24 for v in margins(blind[key],limit))
assert blind['reward']==again['reward']==1 and all(blind[k]==again[k] for k in ['pool','worst','regimes'])
assert max(blind['peak_bytes'],again['peak_bytes'])<=3*2**30 and max(blind['elapsed_ns'],again['elapsed_ns'])<120e9
runs.update(blind1=blind, blind2=again)
lines=[]
p=lines.append
p('''# Role A verification report

## Scope and ground truth

The selected subsystem is the physiological calibration and decoder supervision path. The original release assumes a populated prior file and trained networks. Here a deterministic 500 Hz oscillator and explicit voltage evolution supply research phantoms. Every subject has ten paced calibration beats, twelve ECG lead traces (six frontal and six chest leads), and four distinct query beats. Each suite has 288 independent subjects, 2,880 calibration windows and 1,152 held-out beats. There is no clinical database or model training dependency. CPU-only execution avoids a GPU reservation.

The starter retains the upstream residual blocks, MiniDecoderMSE, clean-latent calculation and frontal derivative kernel. The oracle installs the fitter and replaces the defective beat loss. The verifier imports the actual edited modules in a child process, observes the frozen decoder's forward call, and obtains the three objective values and full gradients through the decoder to a 4 × 4 × 128 noise tensor. In a separate process with fixed kernel digests it independently recomputes those tensors and gradients, then measures how the submitted guidance differs from guidance using the hidden physical parameters. An unrelated executable cannot feed this interface. No name matching or source keyword gate is used.

The substrate was checked against commit dd0a476d490a1ae3dbfd346e9ce57820014ff907. Extracting lines 1–3, 6, 77–105 and 288–347 of vae/vae_model.py and removing trailing blanks reproduces the shipped decoder byte for byte. The prefetch is unchanged.

All twelve channels contribute to estimation of eight independent source vectors. Rapid phase shifts and amplitude restitution interact with the changing clock, missing traces, lead-specific trends, offset steps and colored noise. The oracle jointly fits 80 gain coefficients, 15 morphology terms and eight independent trigger corrections. It projects out drift in differenced traces and uses a linearized constrained solve with analytic derivatives. The last iterations account for groups of contaminated increments, reducing the influence of sustained bursts on weak deflections. A pilot with only pointwise weights gave 12.93% worst atrial headroom. The revised fit improved this margin without increasing the atrial ceiling. The spectral check compares corresponding held-out spectra. The training loss instead uses all pairs to match ensemble statistics.

## Reproduction and evidence

From this private folder, run `./verify.sh build` and `./verify.sh dev1 dev2 fresh1 fresh2 blind1 blind2 nop standalone_bypass decoupled_or_static strong_competent_baseline`. The Docker runs use the authorized tag, no network, two CPUs, no GPU, a 3 GiB memory and swap limit, and automatic container removal. A separate bind mount substitutes only the seed for the independent suite. The trial logs are in runs/. The unfinished GPU draft was preserved privately in previous-draft/. Its observed container memory exceeded the requested 3 GiB ceiling. No draft weights or hidden inputs enter this build. The final manifest uses the requested CPU-only option. Tests ran directly through Docker, without an end-to-end Harbor agent trial.

The independent cases were first run after freezing the revised reference. Their worst guidance headroom was 24.04%, so the ceiling was tightened from 2.10 to 2.06 percent without changing either solver. All controls and both suites were rerun. A third stream (blind, seed 93102847) was generated only after that last threshold change and run twice with no further fitting.

The development stream starts from 218493 and the independent stream from 619043872, with separate per-regime and per-subject random generators. The simulator and metrics are unchanged across streams. Both runs of each stream produced identical unrounded scores in all 72 regime cells. A separate audit in audit_phantom.py checks capture bounds and recomputes every query using an explicit scalar-step recurrence and independent limb arithmetic. The maximum permitted absolute discrepancy in that audit is 1e−12 mV. All 864 subjects passed. Peak absolute ground truth voltages were 2.094, 2.117 and 2.176 mV, respectively, in development, independent and blind streams.

| Run | Reward | Complete verifier (s) | Peak cgroup MiB | 600 s budget / runtime |
|---|---:|---:|---:|---:|''')
for n in runs:
    r=runs[n]
    sec=r['elapsed_ns']/1e9
    p(f"| {n} | {r['reward']:.1f} | {sec:.3f} | {r['peak_bytes']/2**20:.2f} | {600/sec:.2f}× |")
p('''
## Continuous locks

Headroom is 100 × (1 − error / limit). Worst means the maximum over the twelve regime means for that axis. The gate is inclusive and uses full precision. Voltages are in µV, slew in mV/s, spectrum in natural log units and guidance in percent.

| Axis | Lock | Limit | Dev | Dev margin | Independent | Independent margin |
|---|---|---:|---:|---:|---:|---:|''')
for i,axis in enumerate(dev['axes']):
    for key,lim in [('pool',pool),('worst',peak)]:
        p(f"| {axis} | {key} | {lim[i]} | {dev[key][i]:.7g} | {margins(dev[key],lim)[i]:.2f}% | {fresh[key][i]:.7g} | {margins(fresh[key],lim)[i]:.2f}% |")
p('''
### Additional blind replication

Both runs matched on every regime mean. The limits are unchanged.

| Axis | Pooled | Pooled margin | Worst regime | Worst margin |
|---|---:|---:|---:|---:|''')
for i,axis in enumerate(blind['axes']):
    p(f"| {axis} | {blind['pool'][i]:.7g} | {margins(blind['pool'],pool)[i]:.2f}% | {blind['worst'][i]:.7g} | {margins(blind['worst'],peak)[i]:.2f}% |")
p('''
## Invariants

| Hard lock | Dev per run | Independent per run | Allowance |
|---|---:|---:|---|
| Finite fit, schema, physical parameter bounds, all challenge orderings | 288/288 | 288/288 | zero violations |
| Held-out voltage envelope and projected leads | 1152/1152 | 1152/1152 | zero violations |
| Actual decoder calls on submitted loss path | 288/288 | 288/288 | zero omissions |
| Loss values and complete gradient tensors | 864/864 | 864/864 | zero out-of-tolerance values |
| Every regime and pooled lock | 78/78 | 78/78 | zero failures |

The blind stream passed the same invariant counts as the independent stream. The frontal identities are guaranteed by the rendering basis. Scalar and gradient tolerances are 2e−8 absolute plus 2e−7 relative. Categorical gates have no percentage slack. Elapsed time is recorded for resource validation and is not a performance score.

## Negative controls

The untouched starter passes smoke. The separate executable successfully emits parameters for its local input. Both fail all three reference losses on the first production probe. The standalone control runs a complete alternate fitter, leaving production modules unchanged. The static control uses affine detrending, variance-weighted least squares, and frontal projection. The strong control has the same fully differentiable training implementation as the oracle. It fits the full nonlinear morphology, stress responses and trigger corrections with a joint lead-constrained solve, exact AR(1) innovation filtering, per-trace affine nuisance elimination and fourteen iteratively reweighted Huber iterations. It passes every functional gate. Persistent electrode shifts contaminate its innovations beyond the transition, biasing the broad deflections.

| Control | Voltage | Slew | Atrial | Late | Spectral | Guidance | Failed pooled axes | Regimes failing ≥2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|''')
for n in names[-2:]:
    r=runs[n]
    p('| '+n+' | '+' | '.join(f'{x:.7g}' for x in r['pool'])+' | '+str(sum(x>y for x,y in zip(r['pool'],pool)))+' | '+str(sum(len(m)>=2 for m in failures(r,peak)))+' |')
p('''
### Strong control by regime

| Regime | Physical emphasis | Failed regime ceilings |
|---|---|---|''')
for i,(label,f) in enumerate(zip(['Narrow complex with steps','Broad complex, inverted T','Early P and strong restitution','Delayed T and drift','Tall early T','Slow rate and inverted T','Faster pacing with motion','Very broad complex and reduced T','Low T, high colored noise','Frequent electrode steps','Delayed inverted T with motion','Narrow complex with heavy dropout'],misses)):
    p(f"| {i} | {label} | {', '.join(f) or 'none'} |")
p('''
## Contract audit

The public contract defines the zero-based origin, all 299 forward transitions, wrap interval, zero voltage initialization, absence of inter-window history, timing nuisance constraints, exact projection, acquisition units and missingness. It specifies spectral bins, all-pairs versus matched comparisons, normalization, probe source, tensor ordering, exact tolerances and inclusive regime and pooled comparisons. There is no peak detection, sorting decision, tie break or causal streaming window. The only public example is the schema smoke. Difficulty evidence comes from the numerical controls. No frontier model trial was conducted.''')
(base/'A-REPORT.md').write_text(('\n'.join(lines)+'\n'))
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['Paced limit-cycle ECG simulation and robust inverse calibration','Stress-dependent morphology, trigger alignment and frontal lead coupling','Latent beat decoder with state-dependent derivative and spectral supervision'],wrong_controls_failed=4,strong_baseline_failed_regimes=count)
(base/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
