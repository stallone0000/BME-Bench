from pathlib import Path
from datetime import datetime
import json
base=Path(__file__).resolve().parent
dest=base.parents[2]
def load(p): return json.loads(p.read_text())
def trial(agent):
    job=base/('harbor-'+agent)
    assert load(job/'result.json')['stats']['n_errored_trials']==0
    folder=next(job.glob('*/verifier'))
    d=load(folder.parent/'result.json')
    start,end=[datetime.fromisoformat(d['verifier'][x+'_at']) for x in ['started','finished']]
    return folder,(end-start).total_seconds()
o,sec=trial('oracle')
n,ns=trial('nop')
def data(folder): return load(folder/'results.json')
def cases(folder): return data(folder)['cases']
out=[]
add=out.append
add(f"""# Independent GPU verification

**Needs Role A repair.** Both brain-bias pairs exceed the per-pair bending limit. The remaining 14 pairs and all five means pass. The reference maps themselves satisfy every limit. Improve the oracle's smoothness under spatial gain changes while preserving correspondence and cycle accuracy.

## Independence and execution

I inspected only the public handoff and build files before design. All 11 public SHA-256 values matched. No provenance or host leaks were found. The authorized arm64 image retains root. The local CUDA matcher, spatial transformer, velocity integrator and projection/head interfaces correspond to the upstream models_cuda.py and modet kernel. I preserved the prior verifier unread and froze the independent suite in b-controls/independent/frozen.sha256 before oracle access.

Harbor 0.28.0 ran both Docker jobs on the GB10. Both had zero exceptions. Oracle verification took {sec:.6f} s and nop took {ns:.6f} s. The 600 s timeout is {600/sec:.1f} times oracle duration. The worker has 510 s within a 575 s grading deadline. The host CLI logged an optional cost-map lookup failure and used its local backup. Grading uses no network.

Each run hashes the decoder, operators, CUDA source and installed library. A fresh isolated Python process gets only image arrays and spacing as inputs. It calls register with the zero-mode replay and version checks enabled and counts native calls. The parent regenerates targets, rejects malformed field lengths and nonfinite values, and scores in float64. The checks detect ordinary bypasses. Root in a shared container prevents a guarantee against malicious runtime tampering.

## Hidden workloads

Six regimes contribute two pairs each, covering oblique brain motion, breathing, nonlinear MR response, CT streaks, spatial MR bias and a focal abdominal lesion. Four singleton regimes cover a 16-slice slab, increased CT noise, shear and small displacement. Crops span 16 to 56, pitches 0.8 to 2.2 mm. Each pair contributes 1/16 to each mean. All pair limits are mandatory.

Fixed seeds drive compartment texture and noise. Motion combines translation, shear and nonlinear expansion and contraction. Both acquisitions invert maps from a common material frame to below 1e-9 voxel residual. The bias pair multiplies intensity by 1 ± 0.064(x+yz) in normalized coordinates. Reference-only checks passed all 16 pairs with minimum determinant above 0.96. A synthetic boundary fold produced determinant −1 and opposite constant translations gave zero errors.

The grader pools both directions on truth-defined tissue and six-neighbor interface masks. It tests full-grid Jacobians, border-replicated trilinear round trips and equally weighted direction/axis bending. Invalid scans are outside the contract. There are 16 pair checks, one combined mean check and one memory check. An early execution rejection records one failed check.

## Discrimination

| Run | Pass | Fail | Failed regimes | Reward |
|---|---:|---:|---:|---:|""")
for name in ['oracle Harbor','nop Harbor','standalone-bypass','naive','strong-competent-baseline','strong-refined','classical-lk','centered-lk','oracle']:
    folder={'oracle Harbor':o,'nop Harbor':n}.get(name,base/name/'log')
    d=data(folder)
    c=d['counts']
    failed=sum(not v for k,v in d['families'].items() if k not in ('resources','mean','execution')) if c['total']==18 else '—'
    reward=(folder/'reward.txt').read_text().strip()
    add(f"| {name} | {c['pass']} | {c['fail']} | {failed} | {reward} |")
assert cases(o)[1:]==cases(base/'oracle/log')[1:]
add("""
The oracle replay reproduced every numerical score. Nop raised the starter exception. The center-of-mass bypass failed the pyramid hash. Naive averages one head. The two symmetric optical-flow controls combine patch estimates and cycle correction. Strong-refined and classical-lk are archived winners. The fresh centered-lk control fits a local gain and intercept with a regularized 3D motion solve, two-head prior, smoothing and inverse correction. It passes both correspondence means but fails volume, cycle and bending means.

Reproduce controls with bash b-controls/run.sh independent/current/{standalone-bypass,naive,strong-competent-baseline,strong-refined,classical-lk,centered-lk,oracle} from the authoring directory. Raw logs and Harbor jobs are under b-controls/independent/current.

## SLA measurements

Headroom is 100 × (limit − oracle) / limit. Maxima are separate for each method.

| Axis | Oracle | Centered LK | Archived LK | Limit | Headroom |
|---|---:|---:|---:|---:|---:|""")
for kind,limits in [('mean',[.135,.208,.0125,.00134,.00375]),('max',[.198,.268,.0265,.00172,.00470])]:
    for key,limit in zip(['rms','tail','volume','cycle','bend'],limits):
        def val(folder):
            rows=cases(folder)
            return rows[-1]['scores'][key] if kind=='mean' else max(r['scores'][key] for r in rows[1:-1])
        x,y,z=map(val,[o,base/'centered-lk/log',base/'classical-lk/log'])
        add(f'| {key} {kind} | {x:.12g} | {y:.12g} | {z:.12g} | {limit} | {100*(1-x/limit):.2f}% |')
mem=cases(o)[0]
for name,x,limit in [('CUDA bytes',mem['gpu'],2**31),('Combined bytes',mem['gpu']+mem['rss'],3*2**30)]:
    add(f'| {name} | {x} | — | — | {limit} | {100*(1-x/limit):.2f}% |')
bad=[r['scores']['bend'] for r in cases(o) if not r['pass']]
defect=f'ORACLE_FAILED: native Harbor reward 0.0, 16/18 passed. Brain-bias pairs 8 and 9 (zero-based) have bending {bad[0]} and {bad[1]} mm^-1 versus 0.00470 maximum. Reproduced in fresh Docker. For 15% headroom each must be at most 0.003995.'
add('\n'+defect)
(dest/'B-REPORT.md').write_text('\n'.join(out)+'\n')
(dest/'B-STATUS.json').write_text(json.dumps(dict(status='needs_a_repair',defects=[defect]),indent=2)+'\n')
