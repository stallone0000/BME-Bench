from pathlib import Path
import json, re
seed=json.loads(Path('seed_spec.json').read_text())
root=Path('results')
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
runs=controls+['oracle1','oracle2']
def data(n):
 return json.loads((root/n/'metrics.json').read_text())
def fields(n):
 raw=(root/n/'output.log').read_text()
 return tuple(float(re.search(f'^{key} ([0-9.]+)',raw,re.M)[1])/unit for key,unit in [('reward',1),('elapsed_ns',1e9),('peak_bytes',2**20)])
a,b=map(data,runs[-2:])
assert a['clips']==b['clips'] and a['passed'] and b['passed']
assert [fields(n)[0] for n in runs]==[0,0,0,0,1,1]
assert all(fields(n)[2]<3072 and fields(n)[1]<=120 for n in runs)
strong=data(controls[-1])
def misses(x,cap):
 return [k for k,v,m in zip(a['axes'],x,cap) if v>m]
def bad(d):
 return [misses(x,d['regime_limit']) for x in d['regimes']]
multi=sum(len(f)>=2 for f in bad(strong))
assert multi>=4
report=['''# Role A verification report

**Ready for B.** The ARM64 image passed two consecutive clean offline oracle runs on 36 paired acquisitions. All four private controls returned 0.0. The strong control failed six pooled ceilings, at least one ceiling in nine regimes and two or more in seven. In four regimes the same two competing criteria failed together, namely instrument response and half-second rate change. This is a mechanical discrimination result. A frontier agent trial has not been run.

## Scope and real execution

The task extends the registered-video loader and the frozen reader with inverse optical calibration and instantaneous rate reconstruction. It uses the complete pretrained dual-camera inference path. A submitted regional field determines the clean-exposure video presented to the original normalized difference transform, 3-D stems and shared trunk. Physiological-band cross-modulation, four shared temporal and bidirectional channel blocks, complex feed-forward mixing and the differential readout all execute on both the submission and the latent clean scan for every clip. That makes 72 full model calls per verification. The waveform agreement score uses their actual responses. The other five errors measure the physical pulse, its increments, its regional contrasts, instantaneous rate and rate changes directly against imposed flow. Agreement with the network alone cannot pass.

The benchmark uses 16×16 tile averages in place of face crops, with the original 160-frame cadence at 30 Hz. Transit, morphology, amplitude modulation, shutter jitter, missing exposure and the nuisance optics are bench extensions. No patient data, stochastic training, GPU, network access or external packages are needed. The scores characterize a calibrated synthetic bench, with no inference of clinical accuracy. The upstream license travels with the task. Full references and source relationships are in PROVENANCE.md.

Two entry points must be implemented in the vendored modules. The private verifier checks both syntax trees outside those bodies plus byte digests for the sequence kernel and calibration. A separate worker receives only measured arrays and the resulting instrument prediction over binary pipes. Trusted code computes both responses and scores outside that worker. This isolates numerical evaluation from normal module mutations. It is not a security sandbox against a malicious root process. The contract forbids verifier access. The public fixture is a single flat field.

## Port validation

The seed marked GPU use because the upstream fused implementation expects CUDA. The unfused ARM64 port fits the CPU exception. parity.sh compares the port against the original network and original two-direction module with its repository selective_scan_ref and a CPU convolution in place of the CUDA inner kernel. Every calibrated state entry matched exactly (376/376). Relative L2 waveform errors for three seeded dual-camera tensors were 2.84e−7, 4.22e−7 and 3.61e−7. The maximum element error was 2.20e−5 or less. See parity.log. This comparison exercises the original reference math on CPU. It does not compare against a CUDA build.

## Reconstruction and controls

The oracle profiles illumination out of robust weighted regional optical fits. It updates spatial support from coherent residuals and retains cross-region precision. It inverts the two shutter matrices jointly, initializes phase from a local demodulation and fits shared smooth phase, transit offsets, respiratory gains and bed-specific harmonics against both sensor histories. Analytic Jacobians couple the exposure integral, temporal derivatives and local gain trajectories. The rate extension re-estimates common phase from the recovered field. It uses the calibrated response for the separate mandatory waveform score. Fixed seeds and single-threaded numeric libraries remove training and scheduling variability.

The static control uses joint instantaneous inverse-variance optical regression, a zero-phase pulse band and a full-clip spectral peak. The strong control shares the oracle's robust spatial and shutter inversion. It iteratively tracks a local fundamental and overtone, refits harmonic coefficients with the shutter matrices and full precision, and differentiates smoothed phase for rate. Windowed adaptation makes the local response more sensitive to support gaps and fast changes. The standalone control provides the working optical and rate solver as an independent module with no edits to either upstream hook. The untouched starter and standalone module both fail at the unimplemented reader method before clinical scoring.

## Reproduction

Build the environment directory with Docker using the tag bmebench-a-bme-107-icra-ms-rppg-multi-spectral-state:dev. Tested ARM64 image ID sha256:3ce3827209acf776632ea15d26d68dfb92c411e9253854b7d8b610b401a0ec23. The base is bmebench-base-neuro-signal:arm64. Both starter and solved smoke checks passed. Run the following in the private authoring directory.

```sh
bash parity.sh
bash gate.sh nop standalone_bypass decoupled_or_static strong_competent_baseline oracle1 oracle2
python3 handoff.py
python3 report.py
```

Each run starts a fresh root container with --rm, --network none, two CPUs, a 3 GiB cgroup cap and no GPU slot. The test runner starts with zero reward and grants 1.0 only after both sets of ceilings and all physical checks pass. Times below include the full test shell. Peaks use cgroup memory.peak, including both Python processes. Logs and full precision JSON are in results/<run>/.

| Run | Reward | Seconds | Peak MiB | Pooled misses | Regimes ≥1 miss | Regimes ≥2 misses |
|---|---:|---:|---:|---:|---:|---:|''']
for name in runs:
 reward,sec,mib=fields(name)
 if name in controls[:2]:
    counts='entry rejected | — | —'
 else:
    d=data(name)
    counts=f"{len(misses(d['pooled'],d['pooled_limit']))} | {sum(bool(f) for f in bad(d))} | {sum(len(f)>=2 for f in bad(d))}"
 report.append(f'| {name} | {reward:.1f} | {sec:.3f} | {mib:.2f} | {counts} |')
report.append(f"""
The slowest clean verification leaves {600/max(fields(name)[1] for name in runs[-2:]):.2f}× timeout coverage. Both runs returned bit-identical per-clip error vectors. The independent audit in limits.log confirmed finite arrays for 36/36 clips, 23,040 regional samples and 4,320 rate samples. The estimated pulse range was [−1.607481, 1.549810] within [−3,3], minimum regional standard deviation 0.532207 against 0.000001 and rate range [54.825227, 153.760513] within [40,200] bpm. No invariant failures occurred. Discrete gates are all-or-nothing.

## Error margins and wrong-control measurements

Margin is 100 × (ceiling − oracle) / ceiling. The adjacent column uses the oracle as denominator. Worst is the maximum of the twelve three-clip regime means. Both conventions satisfy the requested 15–24% window on every binding lock.

| Lock | Error | Ceiling | Oracle | Margin | Relative to oracle | Static | Strong |
|---|---|---:|---:|---:|---:|---:|---:|""")
for typ,cap in [('pooled','pooled_limit'),('worst','regime_limit')]:
 for idx,axis in enumerate(a['axes']):
    lim=a[cap][idx]; val=a[typ][idx]
    m1=100*(1-val/lim); m2=100*(lim/val-1)
    assert 15<=m1<=24 and 15<=m2<=24
    report.append(f"| {typ} | {axis} | {lim:g} | {val:.8f} | {m1:.2f}% | {m2:.2f}% | {data(controls[2])[typ][idx]:.8f} | {strong[typ][idx]:.8f} |")
report.append('''
## Hidden regimes

Every family includes motion, time-variable illumination, changing pulse rate, local transit differences, asynchronous exposures, highlights, heteroscedastic noise and tile losses. The table identifies the additional stress or dominant operating point. All oracle rows pass all six ceilings.

| ID | Physical regime | Strong control missed ceilings |
|---|---|---|''')
labels=['Slow rhythm and moving illumination','Low contrast with visible sensor noise burst','Faster change with infrared outage','Rapid pulse with left-side visible occlusion','High rate with full visible outage','Strong moving glare with alternating noise floors','Green channel interruption under long exposure','Fast excursion and alternating camera outages','Partial infrared occlusion and visible noise overlap','Low contrast and synchronous blackout','Regional visible occlusion overlapped by infrared loss','Slow rhythm with long sequential camera outages']
for idx,(label,fail) in enumerate(zip(labels,bad(strong))):
 report.append(f"| {idx} | {label} | {', '.join(fail) or 'none'} |")
Path('A-REPORT.md').write_text('\n'.join(report)+'\n')
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['Regional optical-density inversion with asynchronous RGB and NIR exposure','Differential video normalization and 3-D spatiotemporal filtering','Physiological-band cross-spectral modulation','Shared temporal and bidirectional channel state-space scans','Regional pulse morphology and time-varying cardiac rate recovery'],wrong_controls_failed=4,strong_baseline_failed_regimes=multi)
Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
