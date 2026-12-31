import json
from pathlib import Path
import re
base = Path(__file__).resolve().parent
seed = json.loads((base/'seed_spec.json').read_text())
def read(name):
    lines=(base/'logs'/name).read_text().splitlines()
    d={'regime':[]}
    for l in lines:
        if l.startswith("regime "):
            d["regime"].append(list(map(float,l.split()[2:])))
        elif l.startswith(("pooled ","worst ")):
            key,*vals=l.split()
            d[key]=list(map(float,vals))
        elif l.startswith(("seconds ","peak_bytes ","output_sha256 ")):
            k,v=l.split()
            d[k]=v
    d['reward']=float(lines[-2])
    return d
runs = {k:read(k) for k in ('dev1','dev2','fresh1','fresh2')}
for k,record in runs.items():
    assert record['reward']==1 and len(record['regime'])==12
    assert float(record['seconds'])<120 and int(record['peak_bytes'])<3*2**30
    for field in ('output_sha256','pooled','worst','regime'):
        assert record[field]==runs[k[:-1]+'1'][field]
names=['Waveform','Slope','Amplitude','Rate','Rate change']
short=['W','S','A','R','D']
profiles=['Dim desk','Crossing LED','Recovery','Partial cover','Low perfusion','Vigorous nod','White balance cycle','Changing gain','Near harmonic','High ISO','Speech','Repeated rises']
caps={'pooled':[.265,.340,.103,2.10,3.18],'worst':[.328,.421,.126,2.71,4.04]}
def failed(row):
    return [key for key,val,cap in zip(short,row,caps['worst']) if val>cap]
def vec(v):return ' | '.join(f'{x:.6f}' for x in v)
def headroom(v,c):
    h=100*(1-v/c)
    assert 15<=h<=24
    return f'{v:.6f} ({h:.2f}%)'
dev,fresh=runs['dev1'],runs['fresh1']
out=['''# Role A evaluation

## Task and grounding

The instrument samples a tracked 6 by 4 RGB array at 30 Hz for 24 seconds. A nonlinear optical phantom superposes changing absorption, spatially varying perfusion, nuisance motion, multiplicative lighting, camera noise, quantization and asynchronous local occlusion. Two neutral strips observe imperfect illumination proxies. Each run synthesizes 672 independent clips, or 483,840 frames, in bounded memory. The latent waveform changes in amplitude and harmonic shape. Its fundamental follows both slow and respiratory rate modulation. This is a synthetic instrument task, with no clinical efficacy claim.

The student must finish the optical and prediction extensions in the two upstream-derived modules. The fixed code maps raw sensor data through the five-frame difference stem. The first extension supplies a tile field. Spatial attention pools this into quadrants, then four shifted history batches undergo a shared selective scan, triangular recombination and complex frequency residual. Only those four output channels enter the prediction extension. The parent executes the two immutable prefixes after checking their hashes. It passes numeric arrays to separate Python interpreters, keeping the reference signals in the parent. An extra standalone solution cannot substitute for either stage. This separation enforces the data path for ordinary submissions. It is not a security sandbox against hostile root code.

See PROVENANCE.md for the exact mapping and accompanying license records. The CPU specialization avoids training and the CUDA extension. The original forward methods were parsed directly from the read-only checkout in check_port.py and run with the calibrated projections. Maximum absolute differences for the frame stem and spatial attention were zero. The scan differed by 1.15e-7 and the recombined block by 8.09e-8 or less, consistent with the original scan's float32 cast. The spectral calculation matched complex arithmetic within 2.8e-16. A scaled truth trace with a half-bpm offset reproduced the five expected scores to 3.4e-16. See logs/port.

## Reference

The optical stage estimates differential colour, then separates tile-specific response from common time-varying transfer. It iteratively rejects occlusion, estimates the shared transfer outside the pulse band and corrects for measurement error in the reference strips. Local residual dispersion sets the gate. The head follows a spectral ridge, initializes a continuous phase and alternates robust harmonic regression with banded second-difference regularization for amplitude and phase. Retaining harmonics helps pulse slopes but admits noise. Stronger smoothing stabilizes rates while suppressing real changes in rate and amplitude. The metric set measures each consequence separately.

## Verification

Each entry is a new offline Docker container on the authorized ARM64 image with two CPUs, two library threads, no GPU and a hard 3 GiB memory and swap limit. The final dev image is bmebench-a-bme-275-aaai-rhythmmamba-fast-lightweight:dev. Build from the environment directory. The private run.sh accepts a control directory name or oracle, suite dev or fresh, and a log filename. It applies the solution or control, runs the verifier and reads the cgroup memory peak. The oracle additionally runs the schema smoke. No timing measurement enters scoring.

The development seed is 952071. The fresh suite changed only the seed to 381590271 after freezing the implementation and thresholds. Both run pairs produced identical fields and predictions within their respective suites. The digest covers every returned array in order. The stress check tests new draws under the same twelve physical profiles.

| Run | Reward | Verification seconds | 600 s / time | Peak MiB | Output SHA-256 |
|---|---:|---:|---:|---:|---|''']
for key,d in runs.items():
    sec=float(d['seconds'])
    out.append(f"| {key} | 1.0 | {sec:.3f} | {600/sec:.2f}× | {int(d['peak_bytes'])/2**20:.2f} | {d['output_sha256']} |")
out.append('''
## Continuous and hard checks

Headroom is 100 × (cap − error) / cap. Worst denotes the largest of the twelve regime means on each axis. All comparisons use full precision.

| Lock | Axis | Cap | Dev error (headroom) | Fresh error (headroom) |
|---|---|---:|---:|---:|''')
for lock,cs in caps.items():
    for i,c in enumerate(cs):
        out.append(f"| {lock} | {names[i]} | {c} | {headroom(dev[lock][i],c)} | {headroom(fresh[lock][i],c)} |")
out.append('''
| Hard check | Required per run | Dev 1 and 2 | Fresh 1 and 2 |
|---|---:|---:|---:|
| Unchanged cores | 2 | 2 | 2 |
| Finite fields in range and shape | 672 | 672 | 672 |
| Valid signed waveform, nondegenerate | 672 | 672 | 672 |
| Valid rate and slew including margins | 672 | 672 | 672 |
| Regime inequalities | 60 | 60 | 60 |
| Pooled inequalities | 5 | 5 | 5 |

## Mechanical controls

W, S, A, R and D denote waveform, slope, amplitude, rate and rate change. The last column counts regimes violating at least two local ceilings. A dash means the required extension was missing.

| Control | Reward | W | S | A | R | D | ≥2 failures |
|---|---:|---:|---:|---:|---:|---:|---:|''')
for name in ['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']:
    d=read(name)
    assert d['reward']==0
    if 'pooled' in d:
        count=sum(len(failed(row))>=2 for row in d['regime'])
        out.append(f"| {name} | 0.0 | {vec(d['pooled'])} | {count} |")
    else:out.append(f'| {name} | 0.0 | — | — | — | — | — | — |')
assert count>=4 and all(x>c for x,c in zip(d['pooled'],caps['pooled']))
out.append('''
The untouched starter and standalone alternative both reach the missing optical hook. The direct RGB overlap-add chrominance estimator itself returned finite arrays in a separate check across all twelve profiles. The static control subtracts the neutral reference, applies a fixed chromatic projection and estimates a single Welch rate. The strong control uses overlapping local robust ridge fits with linear and quadratic motion terms, a chart regressor, residual-weighted spatial attention, a dynamic programming ridge, complex demodulation, phase refinement and harmonic shrinkage. Both integrated controls completed all 672 clips without a schema failure. The strong control failed all five pooled axes.

| Strong baseline regime | W | S | A | R | D | Violations |
|---|---:|---:|---:|---:|---:|---|''')
for i,row in enumerate(d['regime']):
    out.append(f"| {i} {profiles[i]} | {vec(row)} | {', '.join(failed(row))} |")
out.append('''
## Contract audit

The published contract fixes exposure centers, row and column origins, log units, colour order, sensor clipping and rounding, quadrants, history resets, boundary handling, clip independence, the full-clip slew and range checks, normalization, the exact interior, all valid window starts, mean weights and inclusive thresholds. There is no peak-selection tie or scoring alignment search. One public interface smoke is present. PUBLIC-HANDOFF.md records the public hashes. The controls establish a numerical difficulty floor. No blind frontier-agent trial was run by Role A.''')
(base/'A-REPORT.md').write_text('\n'.join(out)+'\n')
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['RGB optical-depth reconstruction under motion and illumination drift','frame-difference fusion and spatial attention','multi-history selective state scan','complex spectral channel processing','joint blood-volume morphology and instantaneous rate tracking'],wrong_controls_failed=4,strong_baseline_failed_regimes=sum(bool(failed(row)) for row in d['regime']),strong_baseline_failed_multiple_axes_regimes=count)
(base/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
