"""Validate the gate receipts and generate Role A's Round 1 evidence."""
from pathlib import Path
import json, re, hashlib, subprocess

a=Path(__file__).resolve().parent
r=a/'r1'
t=a.parents[1]/'tasks'/a.name
read=lambda f:json.loads(f.read_text())
old,new=[read(r/f'{key}-r0.json') for key in ('original','replay')]
def metrics(d):
    return [v['details']['metrics'] for v in d['cases'] if 'metrics' in v['details']]
assert old['pooled']==new['pooled'] and old['reward']==new['reward']==1
assert len(metrics(old))==12 and metrics(old)==metrics(new)
for row in (r/'locked.sha256').read_text().splitlines():
    digest,name=row.split()
    assert hashlib.sha256((t/name).read_bytes()).hexdigest()==digest
for test in (t/'tests').iterdir():
    x=test.read_bytes()
    y=(r/'heldout'/test.name).read_bytes()
    if test.name=='regimes.py':
        assert b'SEED = 176912' in x
        x=x.replace(b'SEED = 176912',b'SEED = '+(r/'validation.seed').read_bytes().strip())
    assert x==y
def load(mode, suite='dev', i=1):
    path=r/f'{mode}-{suite}-{i}'
    data=read(path/'results.json')
    log=(path/'gate.log').read_text()
    assert data['reward']==float((path/'reward.txt').read_text())==float(mode=='oracle')
    data['seconds']=int(re.search('elapsed_ns (\\d+)',log)[1])*1e-9
    data['peak']=int(re.search('peak_bytes (\\d+)',log)[1])/2**20
    if mode!='nop':
        assert len(data['cases'])==4 and all(len(c['sha256'])==12 for c in data['cases'])
        assert data['peak_rss_mib']<=3072
    if mode=='r0_winner':
        for f in ('backbone.py','eeg_receiver.py'):
            assert hashlib.sha256((a/'a-controls'/mode/f).read_bytes()).hexdigest() in log
    return data

oracle={}
hr=[]
for suite in ('dev','fresh'):
    u,v=[load('oracle',suite,i) for i in (1,2)]
    assert u['pooled']==v['pooled']
    for x,y in zip(u['cases'],v['cases']):
        assert x['sha256']==y['sha256'] and x['epochs']==y['epochs']
    for x in u['cases']+[u['pooled']]:
        hr.extend(x['headroom_pct'].values())
    oracle[suite]=[u,v]
assert len(hr)==50 and min(hr)>=15 and max(hr)<=24
times=[d['seconds'] for pair in oracle.values() for d in pair]
assert max(times)<=150
modes=['strong_competent_baseline','decoupled_or_static','two_epoch_history','standalone_bypass','nop','r0_winner']
controls={m:load(m) for m in modes}
for key,d in controls.items():
    if key=='nop':
        assert 'NotImplementedError' in str(d['errors'])
        continue
    assert len(d['pooled']['failed_axes'])==5
    assert all(len(c['failed_axes'])==5 for c in d['cases'])
strong=controls[modes[0]]
assert not strong['errors'] and all(not c['errors'] for c in strong['cases'])
for n,mode in [(1,'decoupled_or_static'),(3,'two_epoch_history')]:
    for z,y in zip(oracle['dev'][0]['cases'],controls[mode]['cases']):
        assert y['sha256'][:n]==z['sha256'][:n] and y['sha256'][n]!=z['sha256'][n]
print(f'All receipts verified. Margins {min(hr):.2f} to {max(hr):.2f} percent, runtime factor {600/max(times):.2f}')
report=[]
add=report.append
add(f"""# Role A verification | Round 1

Task `{a.name}` remains a single T07_NRE neuro-signal task for Linux arm64. The archived release and prior Role B and C reports describe Round 0. This handoff follows a new direct Docker gate. It makes no claim about a new blind solver trial.

## Why the earlier solution fails

The archived solver recovered each lead inside a Fourier subspace, enforced its energy, scored possible packet faults and retried difficult fits with other leads as guides. Its model assumes a stationary centered filter and independent epochs. In this release skew and contact loading alter the transfer function at each electrode and second. A common-average-referenced 4–16 Hz template derived from earlier complete scalp recordings is subtracted before nonlinear feature formation. Even exact handling of packet faults leaves a mismatched forward model under those assumptions.

The trial had no saved submission tree. I replayed the successful source edits from its session log into a clean copy of the archived starter. The replay passed 16/16 original checks with reward 1.0. All 60 regime metrics and all five pooled metrics match the archived receipt exactly. See `r1/original-r0.json`, `r1/replay-r0.json` and `a-controls/r0_winner/`. The new gate copies those same two files without an adapter, verifies their digests against the run log and scores the original API. The winner produced 48 scored outputs and failed all 25 quality comparisons. Its Round 1 reward was 0.0.

## Instrument and acquisition

The original exported neural backbone, loader, 449-array manifest and frozen weights are byte-identical to the archive. The upstream revision was rechecked against the local source in PROVENANCE.md. The transmitter executes all three convolutional and spectral patch branches. The scorer executes the full six-layer attention encoder and signal-dependent scale weighting network on the unsmoothed original grid. The synthetic radio and cap mechanisms are engineering extensions. No patient data or clinical performance claims are involved.

Four independent 48-second streams each contain 12 successive epochs. The 12 phantom workloads cover focal spikes, generalized discharges, boundary bursts, chirps, sleep spindles, motor modulation, high-frequency bursts, slow waves, burst suppression, slowing, ocular transients, electrode pops and paired losses. Each regime has a distinct feature budget and response range. Each suite has 291,840 missing voltages. The contact process blends new values with existing ones, with abrupt changes per electrode and periodic cap-wide resets. The predictor continues through those resets.

The worker sees one input at a time. The parent owns the targets, verifies the frozen files and loads only the protected prefix. The parent consumes a returned array, removes the exchange files and computes all errors before generating the next epoch. The worker checks input metadata and bytes and frozen state digests before and after calls. A two-epoch replay on fresh instruments checks exact repeatability. Finite samples, the amplitude bound and each lead's energy are mandatory at every commit. Quality failures are collected even when energy fails. The process split enforces the streaming interface for rule-following submissions. It does not sandbox hostile code with container privileges.

## Reference method and calibration

The solution eliminates observed samples and each whole-epoch Fourier stopband. It linearizes the actual multiscale measurement around a constrained estimate and includes the two response derivatives for each second. Local elimination of the response variables retains their coupling to voltage in the global step. Packet residuals share the specified high-precision fault count. The late steps also enforce energy in the local information metric. The next prediction uses the estimated common-average scalp rhythms. This maintains bounded state and never reads another epoch. A smooth fit alone loses slope and local peak fidelity. Aggressive deconvolution amplifies calibration and packet errors, which also disturb the clean-weighted neural representation.

The preliminary probes in `r1/calibration/` used independent development draws 176912, 43193, 25673 and 82014. The final five metrics, limits, solver and tests were hashed in `r1/locked.sha256` before drawing fresh seed {(r/'validation.seed').read_text().strip()}. The held-out verifier differs by that single seed assignment. Clean sources, masks, noise, faults and contact history are redrawn. Firmware widths and coordinate schedules remain fixed. No limit changes followed the fresh draw.

A second implementation in `r1/contract_check.py` checked both sets of 48 epochs including reflected filtering, boundary derivatives, reference updates, exact received positions and the two damaged precision packets per electrode-second. The maximum observed stopband sample residual from rounding was 2.06e-7. The audit checks the float32 rounding bound on the norm of the projected error. A preliminary samplewise diagnostic had used 2e-7, which is not a bound on the peak of an orthogonal projection. This diagnostic is separate from the public energy test. Five derivative rows per scale matched automatic differentiation within 2.24e-7. See `r1/contract-audit.log`.

## Quality receipts

Values and limits below use millionths. Headroom is 100 times one minus the unrounded value divided by its limit. Both suites passed every individual and pooled comparison. The full range was {min(hr):.2f}% to {max(hr):.2f}%. The pooled ceilings are stricter than the means of the corresponding regime ceilings.

| Widths | Error | Ceiling | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|""")
u,v=oracle['dev'][0],oracle['fresh'][0]
def label(x):
    return '/'.join(map(str,x['id'])) if 'id' in x else 'Pooled'
for x,y in zip(u['cases']+[u['pooled']],v['cases']+[v['pooled']]):
    for k in x['values']:
        add(f"| {label(x)} | {k} | {x['ceilings'][k]*1e6:g} | {x['values'][k]*1e6:.3f} | {x['headroom_pct'][k]:.2f}% | {y['values'][k]*1e6:.3f} | {y['headroom_pct'][k]:.2f}% |")
peak=max(c['peak_energy_error'] for d in (u,v) for c in d['cases'])
add(f"""
## Repeatability and resources

Each repeat reproduced all 48 waveform SHA-256 values and all 240 epoch metrics in its suite. The largest absolute lead mean-square deviation was {peak:.4g} against the hard tolerance of 2e-7. The times cover the full test script including initialization, integrity checks and scoring. The slowest oracle took {max(times):.3f} seconds, giving {600/max(times):.2f}× headroom.

| Suite | Run | Reward | Seconds | Time factor | Worker RSS MiB | Cgroup peak MiB |
|---|---|---:|---:|---:|---:|---:|""")
for suite,pair in oracle.items():
    for i,d in enumerate(pair,1):
        add(f"| {suite} | {i} | {d['reward']} | {d['seconds']:.3f} | {600/d['seconds']:.2f}× | {d['peak_rss_mib']:.2f} | {d['peak']:.2f} |")
add("""
## Private controls

Each implemented control produced complete numeric results. The strong control uses the full history, both physical derivatives, exact energy, all scales, robust packet support and joint coarse registration. It alternates calibrated response and voltage updates during fine refinement with twelve final precision iterations. It satisfies recording integrity but misses all five ceilings in every regime. The static version retains full joint inversion within epochs and omits the predictor. The two-epoch version keeps just the two latest predictor contributions. Their first one and three outputs respectively match the oracle byte for byte in every regime. All diverge immediately once an omitted term is required. The standalone estimator uses the received waveform, a colored spectral prior, exact band and energy through the correct API. The no-op leaves the starter untouched.

| Control | Reward | Seconds | Failed regimes | Failed pooled axes | Epochs with integrity errors |
|---|---:|---:|---:|---:|---:|""")
for mode,d in controls.items():
    detail='— | — | —'
    if mode!='nop':
        detail=f"4/4 | 5/5 | {sum(len(c['errors']) for c in d['cases'])}"
    add(f"| {mode} | {d['reward']} | {d['seconds']:.3f} | {detail} |")
add("""
The no-op raised the starter's missing-receiver exception. All other controls fail on quality alone. The table gives individual and pooled errors in millionths for the two primary challenges.

| Control | Widths | Voltage | Slope | Rhythm | Local peak | Representation |
|---|---|---:|---:|---:|---:|---:|""")
for mode in ('r0_winner','strong_competent_baseline'):
    d=controls[mode]
    for c in d['cases']+[d['pooled']]:
        add(f"| {mode} | {label(c)} | "+' | '.join(f"{v*1e6:.3f}" for v in c['values'].values())+" |")
add(f"""
## Reproduction and hygiene

Build the environment under `bmebench-a-{a.name}:r1`. The private `gate` accepts mode, suite (dev or fresh) and run number. Each invocation uses Docker with automatic container removal, network disabled, two CPUs and a 3 GiB cgroup limit. The sole workspace check is the public smoke test. Gate receipts live under `r1/<mode>-<suite>-<run>/`. Run `python3 report.py` to verify the evidence. The public inventory and anonymity audit are recorded in PUBLIC-HANDOFF.md. The Round 1 image was removed after verification.
""")
if __name__=='__main__' and '--publish' in __import__('sys').argv:
    assert (r/'cleanup.log').exists()
    (a/'A-REPORT.md').write_text('\n'.join(report))
    state=read(a/'r0-history/A-STATUS.json')
    state.update(status='ready_for_b',round=1,
        real_system_mechanisms=['Predictive streaming scalp EEG telemetry','Time-varying electrode loading and sub-sample skew','Joint packet and waveform inversion with per-lead energy conservation','Frozen multi-scale neural acquisition and full encoder readout'],
        wrong_controls_failed=len(controls),strong_baseline_failed_regimes=4,
        control_rewards={k:d['reward'] for k,d in controls.items()},
        r0_replay_reward=new['reward'],oracle_rewards={s:[x['reward'] for x in pair] for s,pair in oracle.items()},
        deterministic=True,dev_seed=176912,validation_seed=int((r/'validation.seed').read_text()),
        headroom_pct=[min(hr),max(hr)],min_runtime_factor=600/max(times),image_removed=True,
        receipts='r1/',limits_per_suite=25)
    (a/'A-STATUS.json').write_text(json.dumps(state,indent=2)+'\n')
