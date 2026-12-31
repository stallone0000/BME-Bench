from metrics import root,t,names,read,margins,limits
import json, hashlib
from pathlib import Path
import re
seed=json.loads((root/'seed_spec.json').read_text())
suites=['dev','fresh','blind']
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
lines=[]
add=lines.append
def failed(row, lock):
    return [k for k,v,c in zip(names,row,limits[lock]) if v>c]
def text(label):
    return (root/'evidence'/(label+'.log')).read_text()
def peak(label):
    return int(text(label).splitlines()[-1])
def vector(row):
    return ' | '.join(f'{x:.6f}' for x in row)
def pair(label):
    a,b=(read(label+str(j)) for j in (1,2))
    for key in ['mean','max',*map(str,range(12))]:
        assert a[key]==b[key]
    assert a['reward']==b['reward']==[1.0]
    return a
suite={s:pair(s) for s in suites}
assert 'Interface shapes OK' in text('smoke')
for name in controls:
    assert read(name)['reward']==[0.]
strong=read(controls[-1])
bad=[failed(strong[str(i)],1) for i in range(12)]
assert sum(len(v)>=2 for v in bad)>=4
add("""# Role A engineering report

## What runs

The benchmark tests chamber geometry transfer from paired echo measurements to electrical signals. Each of 24 independent blocks has 320 calibration pairs and 512 new ECG queries with a permuted study gallery. Each query contains five simultaneous 12-lead windows sampled at 250 Hz. Mechanical observations are long-axis contours at two cardiac phases. The verifier knows the underlying triaxial cavity. Rate, electrical axis, premature beats, morphology, projection angle, signal corruption and border errors create separate sources of uncertainty. Twelve regimes each combine two independent blocks. The worker must return its ECG estimates before it sees the gallery.

The pinned code in PROVENANCE.md is on the execution path. The worker uses the original Normalisation with groups ending at 3, 6 and 12. The edited EchoViewAggregator dispatches into the original masked AttentionPooling. The independent verifier rebuilds the same matrices, pools actual view contributions again and scores the held-out correspondence with both directions of the original CLIPLoss. Its other endpoint is cosine top-one search with a continuous four-phenotype error. The fixed files have byte checks and the protected parts of the editable modules have syntax tree checks. Neither a separate executable nor a precomputed answer file is called.

The reference solves the noisy section geometry problem with robust angular regression, a directional correction and reliability logits. It estimates depolarization duration with multilead variable projection and repolarization timing with baseline-orthogonal filters. A beat consensus and within-record rate correction precede robust paired calibration. Its response variables are EDV and EF. ESV and stroke volume follow from the same pair, so independent tuning of each reported metric is impossible. This deliberately synthetic electrical association and the chamber phantom are research test fixtures. No held-out clinical performance, original encoder weights or patient data are claimed.

## Execution and reproducibility

Harbor 0.28.0 parsed the task. Docker used the requested ARM64 image and tag, network disabled, 2 CPUs, thread limits of 2, 3 GiB memory with no additional swap, and no GPU. The code uses CPU operations exclusively. No model or package downloads were needed. Dev uses seed 310572. An independent calibration check uses 96051374 (fresh). It revealed a 14.77% worst stroke-volume margin on a preliminary 3.45 mL limit. The final per-regime ceiling is 3.56 mL. A further blind suite uses 13615707 chosen after the freeze. Only the seed differs. The public smoke found a degenerate constant-target regression case, corrected with a positive floor on robust weights before the final runs.

Rebuild with the prescribed tag and run `gate.sh dev1 dev2 fresh1 fresh2 strong_competent_baseline decoupled_or_static nop standalone_bypass smoke` and `blind.sh blind1 blind2` from this directory. The evidence directory records metrics, reward and cgroup memory. The reported elapsed interval covers the verifier loop including worker startup, generation, model calls, scoring and worker shutdown. Container and verifier import startup are additional. Equal numeric results across repeats are checked for every individual regime, pooled value and maximum.

| Run | Reward | Verify loop seconds | Cgroup peak MiB | 600 s / loop |
|---|---:|---:|---:|---:|""")
for s in suites:
    for j in '12':
        label=s+j
        elapsed=read(label)['elapsed'][0]
        assert elapsed<=120 and peak(label)<=3*1024**3
        add(f'| {label} | 1.0 | {elapsed:.3f} | {peak(label)/2**20:.1f} | {600/elapsed:.1f}× |')
add("""
## Acceptance margins

Each entry is the measured value followed by 100 × (limit − value) / limit. Maximum rows use the largest regime mean for that metric. All computed comparisons use the unrounded values in evidence. Discrete requirements have no slack. All six runs passed the protected code, endpoint, output dimension and dtype, finite value, exact zero padding, token ranges, chamber bounds and positivity checks. The smoke passes with the solution and reports pending implementations on the starter.

| Lock | Axis | Ceiling | Dev | Fresh | Blind |
|---|---|---:|---:|---:|---:|""")
for i,key in enumerate(['mean','max']):
    for j,name in enumerate(names):
        vals=[]
        for s,r in suite.items():
            margin=margins(r,key)[j]
            vals.append(f'{r[key][j]:.6f} ({margin:.2f}%)')
        add(f"| {key} | {name} | {limits[i][j]} | "+' | '.join(vals)+' |')
add("""
## Wrong controls

The standalone attempt installs the full strong implementation in a different directory with its own wrapper. The required two upstream functions stay untouched. Both that attempt and the untouched starter stop at the unimplemented projection. The static version uses quality-only pooling and a fixed-window median waveform ridge regressor. The strong version uses angular harmonics with iteratively reweighted fitting, robust area-length correction, electrical realignment, multiscale width and derivative statistics, repolarization energy moments, rate and waveform features, leave-one-out selection of feature blocks and regularization, then robust refitting. It receives the same calibration evidence and follows the complete interface. Its errors are numerical failures of the clinical objectives. No solver identity is used in grading.

| Control | Reward | Pooled failures | Regimes over any maximum | Regimes over at least two |
|---|---:|---|---:|---:|""")
for name in controls:
    r=read(name)
    if 'mean' not in r:
        assert 'NotImplementedError' in text(name)
        add(f'| {name} | 0.0 | Interface failure | N/A | N/A |')
        continue
    fail=[failed(r[str(i)],1) for i in range(12)]
    add(f"| {name} | 0.0 | {', '.join(failed(r['mean'],0))} | {sum(bool(v) for v in fail)} | {sum(len(v)>=2 for v in fail)} |")
add("""
| Control and lock | Echo | EDV | EF | SV | Alignment | Retrieval |
|---|---:|---:|---:|---:|---:|---:|""")
for name in controls[2:]:
    for key in ['mean','max']:
        add(f'| {name} {key} | '+vector(read(name)[key])+' |')
add("""
### Strong control by regime

| Shift | Echo | EDV | EF | SV | Alignment | Retrieval | Exceeded |
|---|---:|---:|---:|---:|---:|---:|---|""")
for i,shift in enumerate(['Faster rate and drift','High EMG and slower rate','Lead motion bursts','Ectopic complexes','T inversion','Axis dispersion','Foreshortening','Contour failures','Directional dropout','Dilated and impaired','Small cavity and low EF','Mixed noise and high EF']):
    add(f'| {i} {shift} | '+vector(strong[str(i)])+' | '+(', '.join(bad[i]) or 'None')+' |')
add("""
The strong control is a mechanical difficulty check. No frontier agent trial was run. The prefetch remains read-only and the private license accompanies the vendored excerpts. PUBLIC-HANDOFF.md inventories the public artifacts.
""")
(root/'A-REPORT.md').write_text('\n'.join(lines))
print('strong',sum(bool(v) for v in bad),sum(len(v)>=2 for v in bad))
