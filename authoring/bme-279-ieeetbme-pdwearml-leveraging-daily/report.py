"""Assemble evidence from the final direct Docker runs and check metric limits."""
from pathlib import Path
import json
import re

a = Path(__file__).resolve().parent
t = a.parents[1]/'tasks'/a.name
s = json.loads((a/'seed_spec.json').read_text())
src = (t/'tests/verify.py').read_text()
def limits(name):
    return [float(x) for x in re.search(name+r' = np.array\(\[(.*?)\]',src)[1].split(',')]
pool = limits('POOL')
local = limits('LOCAL')
def fmt(values):
    return ' / '.join(f'{x:.6f}' for x in values)

class Evidence:
    def __init__(self, name):
        self.name = name
        text = (a/'release'/f'{name}.log').read_text()
        self.reward = re.search(r'^[01]\.0$', text, re.M)[0]
        clock = re.search(r'real\s+(\d+)m([\d.]+)s', text)
        self.seconds = int(clock[1])*60+float(clock[2])
        self.mb = int(text.strip().splitlines()[-1])/1048576
        self.rows = [[float(x) for x in row.split()] for row in re.findall(r'^\d+ \[(.*?)\]',text,re.M)]
        self.metrics = []
        self.failures = []
        self.multi = []
        if self.rows:
            self.metrics = [float(x) for x in re.search(r'pooled \[(.*?)\] max \[(.*?)\]',text)[1].split()]
            self.maxima = [float(x) for x in re.search(r'max \[(.*?)\]',text)[1].split()]
            assert len(self.rows)==16 and len(self.metrics)==5 and len(self.maxima)==4
            for i,(e,q,b,c,p) in enumerate(self.rows):
                limits_for_case = local.copy()
                if i>=12:
                    limits_for_case[2]=.0365
                hits = [k for k,(v,h) in enumerate(zip([e,b+.3*q,c,p],limits_for_case)) if v>h]
                if hits:
                    self.failures.append(i)
                if len(hits)>=2:
                    self.multi.append(i)

dev,second,blind,repeat = [Evidence(n) for n in ('oracle1','oracle2','fresh1','fresh2')]
assert dev.rows == second.rows and blind.rows == repeat.rows
hold1,hold2 = [Evidence(n) for n in ('fresh3','fresh4')]
assert hold1.rows == hold2.rows
oracles = [dev,second,blind,repeat,hold1,hold2]
controls = [Evidence(n) for n in ('nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','overtone_tracker')]
assert all(x.reward=='1.0' and x.seconds<=120 and x.mb<3072 for x in oracles)
assert all(x.reward=='0.0' for x in controls)
assert all(len(x.multi)>=4 for x in controls[-2:])
out = ['''# Round 0 engineering report

## Scope and integration

The challenge extends wrist accelerometry feature extraction for brief supervised daily tasks. The output is an observable in SI units. Hidden data are mechanical simulations of overlapping motion and tremor sources, with no hospital data, labels, trained weights or network dependency. This is an engineering test of recovering a latent signal before feature-based assessment. It establishes no diagnostic validity or clinical accuracy. See PROVENANCE.md for the paper and commit.

The actual execution chain is runner.process → FeatureExtractWithProcess1 → featureExtract → ActivityCombLoader.merge_horizontal → reconstruct. The four-channel magnitude and standardized filter path retains physical scale. Disjoint activity clocks are fused by one aligned feature row per task. The three 4-column blocks determine reliability in the reference solution. Original bandpass functions, autocorrelation and spectral density code run during inference or evaluation. The reader recomputes the features separately on the clean source and candidate. It scores every full window and gives the terminal window equal weight. The release adapts the watch and research paths to one rate-aware kernel. It does not require replicating the original classifier or relying on a synthetic mapping to a clinical stage.

Both editable modules are checked against starter digests. Fixed runner and kernel digests must match. The grader passes sensor arrays to a separate Python process, with labels and scoring in the parent. Student stdout carries only fixed-size float64 samples. An extra standalone entry point never receives observations. This is an integration guard in the shared Harbor container, not an adversarial security boundary.

## Coupled inference

Reference separation estimates task vibration axes from robust overtone covariance and local frame polarization. It fits a source plane in the crowded tremor band per activity. The least constrained joint direction of their normals supplies a subject axis. Spatial rejection uses this axis to recover amplitude after nuisance projection. A joint frequency vote weighted by horizontal time features then drives a soft, noise-dependent time-frequency mask, overlap-add synthesis and vector range limiting. The amplitude gate trades quiet leakage against sensitivity at onset and the frequency mask trades shape against interference. A strong low-frequency motion axis is unreliable under tilt. Switching the control to the overtone alone still leaves estimation bias and transition errors.

There are 512 independent subject triplets per suite, 1,536 recordings and 41,472 overlapping windows, balanced by sampling rate and nominal source amplitude. The 16 regimes in generator order are ordinary sway, accelerated cadence drift, contact loading, strong mechanical line, off-axis vibration, broadband noise, frequency wander, low duty cycle, repeated shocks, directional wobble, low and high carrier, and four combined regimes with noise plus off-axis coupling, rapid cadence changes, weak vibration or large axis drift. Task-specific rotations of gravity, voluntary harmonics, mechanical overtones and damped contacts are simulated prior to quantization. The reference is available by construction from an independent latent component. The model assumes one dominant tremor direction and is deliberately more identifiable than unrestricted wrist recordings.

## Reproducibility

Harbor's installed Task parser validated the task. Direct ARM64 Docker checks used two CPUs, all four thread caps at two, no network or GPU, 3 GiB memory and swap-total limits, and automatic removal. Each run began from the starter image, with the solution or control and tests mounted read-only. The reward came from tests/test.sh. Each pair produced identical per-regime scores at logged precision. Independent scalar checks at both rates matched all 27 RMS windows, lag sums and explicit periodograms within 1e-12. Nonfinite and overrange signals were rejected. On a perfect reconstruction the quiet metric still measures the small real signal present in quiet windows. Development uses seed 871042. The validation pair fresh1 and fresh2 uses seed 345025791. The additional blind pair fresh3 and fresh4 uses seed 698710331. In each case only the root seed changes. All subjects are regenerated. Early simulations with 12 regimes were used for development. Four combined regimes were added to challenge the overtone-aware variant. An initial 16-regime calibration pass on seed 57481309 passed, but the worst waveform and amplitude margins were below 15%. The validation pair also passed but showed larger local variation for amplitude and periodicity than expected. We kept the five pooled thresholds from validation, combined regional active and quiet errors into one constraint, and allowed a slightly higher regional periodicity error in the four compound stress cases. The reconstruction algorithm remained frozen across calibration, validation and blind evaluation. The second independent seed was first used after locking the rubric.

| Run | Reward | Verifier seconds | 600 s / elapsed | Peak cgroup MiB |
|---|---:|---:|---:|---:|''']
for r in oracles:
    out.append(f'| {r.name} | {r.reward} | {r.seconds:.3f} | {600/r.seconds:.1f}× | {r.mb:.1f} |')
out += ['''
Headroom is 100 × (ceiling − error) / ceiling. Local rows use the largest error in the applicable regimes. For periodicity we show separate maxima for the 12 single and four combined stress regimes. The tighter normalized margin of those two rows is the effective worst-case periodicity margin. All entries are m/s² before conversion to percentages. The hard range, shape, finiteness, integration and complete-coverage checks are binary and all passed in each reference run.

| Lock | Ceiling | Dev | Margin | Validation | Margin | Blind | Margin |
|---|---:|---:|---:|---:|---:|---:|---:|''']
def summary(r):
    return r.metrics+r.maxima[:2]+[max(x[3] for x in r.rows[:12]),max(x[3] for x in r.rows[12:]),r.maxima[-1]]
for label,h,x,y,z in zip(['Pooled E','Pooled Q','Pooled A','Pooled C','Pooled P','Worst E','Worst A + 0.3 Q','Worst C single','Worst C combined','Worst P'],pool+local[:3]+[.0365,local[3]],summary(dev),summary(blind),summary(hold1)):
    out.append(f'| {label} | {h:.4f} | {x:.8f} | {100*(1-x/h):.2f}% | {y:.8f} | {100*(1-y/h):.2f}% | {z:.8f} | {100*(1-z/h):.2f}% |')
out.append('''
The blind trial has four pooled errors inside the 15–24% target. The quiet row is 0.41 percentage points above that band. The single-stressor periodicity row is nonbinding on blind and validation subjects. The combined-stressor row binds the worst periodicity error on both. The smallest periodicity margin across the two groups is 17.38% for development, 15.74% for validation and 19.87% for the final blind set. No pooled error or effective worst-case metric has more than 28% slack. The individual margins are included to distinguish the separate regimes from the binding checks.

## Negative controls

The static control filters each activity independently. The strong control uses robust motion and fast-band covariance estimates, weighted local principal directions, joint spatial inference, a subject spectral prior, dynamic programming with quadratic frequency continuity cost, adaptive gain, inverse synthesis and range limiting. The extra control uses the same tracker with the vibration overtone as the directional reference. Both use the full three-activity interface. Failure counts in the last column require two distinct dimensions in the same regime. The joint amplitude and leakage limit counts once.

| Control | Reward | Pooled E / Q / A / C / P | Any local failure | Multiple dimensions |
|---|---:|---|---:|---:|''')
for r in controls:
    values = fmt(r.metrics) if r.metrics else 'Integration rejected'
    out.append(f'| {r.name} | {r.reward} | {values} | {len(r.failures) if r.rows else "—"} | {len(r.multi) if r.rows else "—"} |')
out.append('')
for r in controls[-2:]:
    out.append(f'* {r.name} exceeds multiple local bounds in zero-based regimes '+', '.join(map(str,r.multi))+'.')
out.append('''
Raw evidence is in release/*.log. The private run script sets the resource flags. Build the exact task dev tag from environment/, then use reproduce from the benchmark root with the run names in the tables. For fresh1 and fresh2 set SUITE to the absolute validation directory. For fresh3 and fresh4 use the external directory. The audit script produces PUBLIC-HANDOFF.md. No external agent trial was run. Control failures establish mechanical discrimination only.''')
(a/'A-REPORT.md').write_text('\n'.join(out)+'\n')
print('\n'.join(out[-20:]))

status = {
    "status": "ready_for_b",
    "task_id": s["task_id"],
    "subdomain": s["subdomain"],
    "stack": s["stack"],
    "gpu_required": False,
    "repo_url": s["repo_url"],
    "commit_sha": s["head_sha"],
    "real_system_mechanisms": [
        "100/200 Hz calibrated wrist filtering and magnitude fusion",
        "Joint three-activity vector tremor separation under tilt and mechanical harmonics",
        "Overlapping-window amplitude, autocorrelation and spectral feature recovery"
    ],
    "wrong_controls_failed": len(controls),
    "strong_baseline_failed_regimes": len(controls[-2].multi),
    "overtone_tracker_failed_regimes_on_multiple_axes":len(controls[-1].multi)
}
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
