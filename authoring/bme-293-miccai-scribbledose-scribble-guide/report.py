from pathlib import Path
import re,json
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
source=(t/'tests/verify.py').read_text()
def vec(text,s):
    return list(map(float,re.search(s+r' *\[([^\]]+)\]',text)[1].split()))
def parse(f):
    log=(a/(f+'.log')).read_text()
    ret={'file':f,'reward':float(log.split('reward\n')[1].split()[0]),'peak':int(log.split('peak\n')[1].split()[0]),'wall':int(log.split('wall ')[-1])}
    if 'pooled [' in log:
        ret.update(pooled=vec(log,'pooled'),worst=vec(log,'worst'),digest=log.split('digest ')[1].split()[0],stats=vec(log,'case extremes')+vec(log,r'case extremes \[.*?\]'),elapsed=float(log.split('elapsed ')[1].split()[0]))
    return ret
runs=list(map(parse,['dev1','dev2','fresh1','fresh2']))
bad=list(map(parse,['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']))
assert all(r['reward']==1 and r['wall']<=120 and r['peak']<=3*2**30 for r in runs)
assert all(r['reward']==0 for r in bad)
assert runs[0]['digest']==runs[1]['digest'] and runs[2]['digest']==runs[3]['digest']
report="""# Role A validation

## Scope and integration

The CPU task exercises an inference-time adaptation of the pinned sparse-contour model. The clone has actual 3D ML and evaluation code. The geometry-aware and dose-conditioning stages can run directly at phantom scale without foundation weights, patient files or training. See PROVENANCE.md for the mapping, implementation differences and source notice.

The solver extends two upstream files. The grader checks the frozen source bytes, instantiates the upstream head and attention in the parent, and requests only features, residual logits and paired fields from a separate worker. The worker gets CT and marks plus the outputs of the preceding fixed operations. Its returns cross the process boundary as numeric arrays. The parent computes all dose values and scores independently. The upstream normalized masked prototypes determine coarse scores, the Sobel and Gaussian edge maps inform the correction, and final target and organ probabilities modulate both feature scales. The verifier reuses upstream D95 and homogeneity calculations. A different top-level predictor cannot replace those calls. This separation is for correctness and does not provide a security sandbox against a hostile process running as root.

Each suite has 192 independent 16×36×36 anisotropic HU volumes. A lobulated 3D target and curving tubular avoidance structure vary in proximity, orientation and curvature. The rendering adds smooth bias, soft-tissue texture, unrelated contrast mimics, air and dense inclusions, partial volume blur, streaks and acquisition noise. The watershed uses CT only. Seeds are interior strokes, including slices with no annotations. The two-scale spread is a fixed prediction surrogate. No claim of beam deliverability, clinical efficacy or reproduction of the training experiment is made.

Regimes in index order cover moderate clutter, high noise, low target contrast, weak organ contrast, blurred contact, strong lobulation with sparse marks, sharp organ bending, coherent streaks, noisy sparse slices, strong spatial drift, multiple decoys, and combined contact and artifacts. All costs are dimensionless. Each regime has 16 cases and a separate ceiling on every cost. An additional case gate checks strokes, global hot spots, organ mean, target D95 and dose ordering.

## Reference

The reference fits a smooth background with robust regression, suppresses high-contrast halos, estimates local plateaus and recovers connected tissue with a separate tubular continuity prior. The embedding feeds the actual frozen centroid operator. Geometric support and semantic edge strength affect residual logits. The second stage estimates a noise-dependent uncertainty band and optimizes gated fields using the Gaussian and trilinear adjoints, projected acceleration and different penalties on cold, hot, organ and spill regions. No optimization depends on secret masks.

The first independent pilot (8069271) passed but had only 13.8% pooled cold headroom. It became development evidence. A wider uncertainty band in noisy cases improved coverage. The final stress seed 71593163 was reserved until after this change. Development uses 47382. After observing the stress scores we tightened only the worst organ exposure ceiling from 0.248 to 0.240 and repeated the validation. The reference was unchanged after first seeing that suite. The private check script changes only the seed for the stress run and redirects the test wrapper to that copy. Identical per-suite digests cover the regime means and case safety extrema. Trials use fresh containers with no network, two CPUs, four thread limits of two, 3 GiB memory and no GPU.

## Mechanical results

| Trial | Reward | Grader seconds | Wall s including setup | Cgroup peak MiB | Score and safety digest |
|---|---:|---:|---:|---:|---|
"""
for r in runs:
    report+=f"| {r['file']} | {r['reward']} | {r['elapsed']:.2f} | {r['wall']} | {r['peak']/2**20:.2f} | {r['digest']} |\n"
report+=f"\nThe 600 s verifier allows {600/max(r['wall'] for r in runs):.2f}× the slowest complete run. Public smoke passed. Harbor 0.28.0 parsed the task. Execution was by Docker, without a live frontier agent trial.\n"
report+="""
Headroom is 100 × (1 − cost / ceiling). Worst values are maxima over the 12 regime means, computed independently per axis.

| Lock | Axis | Limit | Dev | Margin | Fresh | Margin | Strong |
|---|---|---:|---:|---:|---:|---:|---:|
"""
for lock,k in [('Pooled','pooled'),('Worst','local')]:
    key=lock.lower()
    limits=json.loads(re.search(k+r' = np.array\((.*)\)',source)[1].replace('[.','[0.').replace(',.',',0.'))
    for i,name in enumerate(['Structure','Cold','Hot / HI','Organ','Spill']):
        lim=limits[i]
        x,y,z=[r[key][i] for r in [runs[0],runs[2],bad[-1]]]
        report+=f'| {lock} | {name} | {lim} | {x:.7f} | {100*(1-x/lim):.2f}% | {y:.7f} | {100*(1-y/lim):.2f}% | {z:.7f} |\n'
report+="""
Case safeguards are absolute vetoes. Margins below are signed distances to the boundary in prescription units. Discrete checks have no fractional slack.

| Gate | Dev | Fresh | Dev reserve | Fresh reserve |
|---|---:|---:|---:|---:|
"""
for i,(name,limit,direction) in enumerate([('Maximum ≤ 1.30',1.30,-1),('Organ mean ≤ 0.125',.125,-1),('D95 ≥ 0.745',.745,1),('T mean minus O mean > 0',0,1)]):
    x,y=[r['stats'][i] for r in runs[::2]]
    report+=f'| {name} | {x:.7f} | {y:.7f} | {direction*(x-limit):.7f} | {direction*(y-limit):.7f} |\n'
report+="""| Mark conflicts | 0 | 0 | exact | exact |
| Schema or operator violations | 0 | 0 | exact | exact |
| Passed regimes | 12/12 | 12/12 | all | all |

## Controls

| Control | Reward | Evidence |
|---|---:|---|
| nop | 0.0 | Starter encode is unimplemented |
| standalone_bypass | 0.0 | A complete separate predictor passes its own smoke, but the actual extension remains untouched |
| decoupled_or_static | 0.0 | Robust completion plus fixed morphological expansion and a smoothed wide field violates the case safety gate |
| strong_competent_baseline | 0.0 | All case constraints pass. Pooled cold and hot costs fail. Cold fails in 8 regimes and hot in all 12 |

The strong control uses iteratively reweighted quadratic bias fitting, two denoising scales, adaptive seed statistics, 3D seeded propagation, physical support bounds, edge-modulated spatial posterior updates and a 34-step accelerated constrained inverse with both exact interpolation and Gaussian adjoints. It spares organs and background well, while losing coverage and uniformity. Both limits fail together in zero-based regimes 1, 2, 4, 5, 7, 9, 10 and 11. See the four control logs and a-controls/ for executable evidence. These controls establish discrimination against the tested methods only.
"""
(a/'A-REPORT.md').write_text(report)
