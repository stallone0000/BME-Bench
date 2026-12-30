from pathlib import Path
import json
import ast

here = Path(__file__).resolve().parent
seed = json.loads((here/'seed_spec.json').read_text())
task = here.parents[1]/'tasks'/here.name
controls = ['nop','standalone_bypass','chordal_score','ambient_pool','decoupled_or_static','strong_competent_baseline','full_covariance_local']
def result(name):
    lines = (here/'results'/(name+'.log')).read_text().splitlines()
    assert lines[-1].startswith('peak_bytes ')
    d = dict(reward=lines[-3],time=int(lines[-2].split()[1]),peak=int(lines[-1].split()[1]),rows=[])
    for line in lines:
        cols=line.split()
        if not cols:
            continue
        if cols[0] in ('pooled','worst'):
            d[cols[0]]=list(map(float,cols[1:]))
        if cols[0]=='regime':
            d['rows'].append(list(map(float,cols[2:8])))
    return d
names='wave gap change routing latent readout'.split()
caps={}
for line in (task/'tests/verify.py').read_text().splitlines():
    for mode,key in [('MEAN','pooled'),('WORST','worst')]:
        if line.startswith(mode+' ='):
            caps[key]=ast.literal_eval(line.split('array(')[1][:-1])
runs=[f'oracle_{k}{n}' for k in ('dev','fresh') for n in [2,3]]
ors=[result(k) for k in runs]
assert all(d['reward']=='1.0' and len(d['rows'])==12 and d['time']<=120 and d['peak']<3*2**30 for d in ors)
assert ors[0]['rows']==ors[1]['rows'] and ors[2]['rows']==ors[3]['rows']
dev,_,fresh,_=ors
lines=['''# Role A engineering report

## Scope and fit

This is a new T01_BSP task. No prior B or C report existed. The paper, release commit, license and section-to-code crosswalk are documented in PROVENANCE.md. The release contains real PyTorch inference operators. This benchmark uses short PSG calibration waveforms, not a training run. The sleep application and model geometry come from the paper. The two-track telemetry limit, hidden source and hardware dynamics, noise phantoms and fidelity objectives are benchmark extensions. There are no patient records, diagnostic claims or stochastic learning steps.

A one-second EEG bank contains alpha, slow-wave and spindle motifs. EOG contains quiet, paired excursion and rolling-eye potentials. EMG includes suppressed activity, sustained tone and a burst. Samples use 100 Hz and the physical amplitude scales in the contract. Each of twelve regimes has 176 independent records of 42 packets with a pre-roll. The suite has 88,704 scored packet times. A semi-Markov microstate, asynchronous electrode delays, cross-talk, variable gain, changing lead contacts and missing channels interact with full spatiotemporal covariance. Regimes cover frontal blinks, ocular drift, tremor, reference slip, slow contact loss, clock wander, jaw cross-talk, shared motion, low EEG gain, ocular detachment, muscle lead fade and mixed arousal.

## Critical execution path

For all 729 ordered edges per regime the verifier calls the vendored EEGEncoder convolution blocks, expert lifts, projection into the mean-curvature manifold, two layers of two-head directed attention, HypLayerNorm, intrinsic pooling, HypLinear and the released LorentzMLR. These are fixed reproducible probes. The training pipeline and heavy dependencies are absent. Calibration is checked independently, including intrinsic descent for the final center. The validated attention, latent vectors and logits directly enter scoring. No alternate executable interface is accepted. The pristine syntax outside the three repair bodies is checked before a separate worker invokes the model.

The oracle whitens only present sensor coordinates. It contracts the quadratic response of two adjacent motifs with packet gains and integrates the contact, duration and source chain in both time directions. The replay stage evaluates paired paths on a reduced state lattice. It retains both matchings of neighboring unordered pairs, with waveform, missing-lead, event and nonlinear risk terms in one path objective. This is a constrained approximation, with no global optimality claim. The verifier independently constructs a sparse 80-state environmental process and computes conditional edge means. A third check in a-controls/direct_check.py explicitly synthesizes all 729 waveforms and sums two-packet hypotheses in four regimes. Maximum absolute disagreement with both inference implementations was below 1.1e−14 (results/direct.log).

## Calibration and reproducibility

Ceilings were set from development seed 45902 before independent seed 718933. The second suite retains the calibrated physical profiles but redraws records, states, dwells, gains, missingness and Gaussian noise independently. The contract fixes all clock origins, packet edges, mask semantics, pre-roll and terminal behavior. No uniquely preferred tie resolution is required. The sole public fixture checks shapes, dtype and range. The final image was built with ./build, then tested with ./trial and the control names below. The final ARM64 image digest is in results/image.log. Its public smoke passed after the oracle patch. The wrapper runs offline as root with two CPUs, two math threads per library, and a 3 GiB cgroup limit including swap. GPU count is zero because deterministic CPU inference fits. Full logs are in results/.

| Clean run | Reward | All checks | Seconds including startup | Peak GiB | Timeout factor |
|---|---:|---:|---:|---:|---:|''']
for k,d in zip(runs,ors):
    lines.append(f"| {k} | {d['reward']} | 12/12 | {d['time']} | {d['peak']/2**30:.3f} | {600/d['time']:.2f}× |")
lines.append('''
Within each pair all 72 regime values were identical at printed full precision. The discrete conditions passed on every run, including int64 range, two tracks with pre-roll, the immutable scaffold, finite bank outputs, positive sheet, self-exclusion and stochastic rows. Calibration agreement and manifold tolerances are hard correctness checks. No partial credit is available. Continuous headroom below is 100 × (ceiling − measured loss) / ceiling. Worst is the maximum over regimes on that axis.

| Axis and lock | Limit | Dev loss | Dev margin | Fresh loss | Fresh margin |
|---|---:|---:|---:|---:|---:|''')
for key in ['pooled','worst']:
    for j,name in enumerate(names):
        cap=caps[key][j]
        x,y=dev[key][j],fresh[key][j]
        a,b=100*(1-x/cap),100*(1-y/cap)
        assert 15<=a<=24 and 15<=b<=24
        lines.append(f"| {name} {key} | {cap} | {x:.8f} | {a:.2f}% | {y:.8f} | {b:.2f}% |")
lines.append('''
## Wrong controls

The untouched and standalone cases fail at the required model entry point. The standalone file performs full probabilistic recovery and waveform-pair quantization outside the upstream class. A separate invocation verified its output shape and code range (results/standalone_format.log). Two single-operator ablations retain the rest of the reference and restore one released approximation each. Both are rejected by the independent calibration test.

The static control integrates the full packet covariance and all delays while replacing the physiological and hardware dynamics with stationary averages. The strong control fits maximum-likelihood separable sensor and temporal covariance factors by alternating conditional updates for every hardware state, then uses the full duration, contact and code smoother and the joint path optimizer. This is a standard structured covariance approximation. A second numerical control uses the exact nonseparable posterior and exhaustively minimizes waveform and gap risk over all pairs at each tick, then chooses the best warm-up and track matching for nonlinear risk.

| Control | Reward | Pooled axes over | Regimes over | Regimes over on ≥2 axes | Seconds | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|''')
numeric={}
for k in controls:
    d=result(k)
    assert d['reward']=='0.0' and d['peak']<3*2**30
    if 'pooled' in d:
        assert len(d['rows'])==12
        over = lambda a,c:sum(x>y for x,y in zip(a,c))
        a=over(d['pooled'],caps['pooled'])
        counts=[over(row,caps['worst']) for row in d['rows']]
        b=sum(n>0 for n in counts)
        c=sum(n>=2 for n in counts)
        numeric[k]=(d,counts)
        if k=='strong_competent_baseline':
            assert c>=4 and a>=2
            strong=c
    else:
        assert k in controls[:4]
        a=b=c='—'
    lines.append(f"| {k} | {d['reward']} | {a} | {b} | {c} | {d['time']} | {d['peak']/2**30:.3f} |")
lines.append('''
| Numerical control, pooled | Wave | Gap | Change | Routing | Latent | Readout |
|---|---:|---:|---:|---:|---:|---:|''')
for k,(d,counts) in numeric.items():
    lines.append('| '+k+' | '+' | '.join(f'{x:.7f}' for x in d['pooled'])+' |')
lines.append('\nThe following counts use individual regime ceilings in regime order 0 through 11.\n')
for k,(d,counts) in numeric.items():
    lines.append(f"* {k} exceeded {', '.join(map(str,counts))} axes.")
lines.append('''
The full-covariance local control achieves lower pooled waveform and gap losses than the oracle. Its change, latent and readout losses exceed their pooled ceilings. This verifies a real cost to optimizing just the signal reconstruction.

These tests establish deterministic numerical discrimination. No live frontier-agent trial was performed. The physiological signals are synthetic, and generalization was tested on independent recordings under the specified calibrations. No extension to patient performance is implied.''')
(here/'A-REPORT.md').write_text('\n'.join(lines)+'\n')
status=dict(status='ready_for_b',task_id=here.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['PSG electrode mixing, clock displacement and colored noise inversion','duration and contact conditioned smoothing','multi-curvature directed attention and intrinsic aggregation','two-track waveform and nonlinear replay optimization'],wrong_controls_failed=len(controls),strong_baseline_failed_regimes=strong)
(here/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
