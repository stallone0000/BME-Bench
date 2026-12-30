import json
from pathlib import Path
from datetime import datetime
b=Path(__file__).resolve().parent
a=b.parent
jobs=a.parents[1]/'synth/b-verify-jobs'
def read(p):
    return json.loads(p.read_text())
rows=[]
data={}
for name in ['oracle','nop','standalone-bypass','naive','strong-competent-baseline','strong-refined']:
    runtime='—'
    if name in ('oracle','nop'):
        job=jobs/(a.name+'-'+name)
        stats=read(job/'result.json')['stats']
        assert stats['n_errored_trials']==0 and stats['n_completed_trials']==1
        d=next(job.glob('*/verifier'))
        v=read(d.parent/'result.json')['verifier']
        runtime=(datetime.fromisoformat(v['finished_at'])-datetime.fromisoformat(v['started_at'])).total_seconds()
    else:
        d=b/name/'log'
    result=read(d/'results.json')
    data[name]=result['cases']
    c=result['counts']
    rows.append(f"| {name} | {c['pass']} | {c['fail']} | {(d/'reward.txt').read_text().strip()} | {runtime} |")
o=data['oracle']
r=data['strong-refined']
assert all(x['scores']==y['scores'] for x,y in zip(read(b/'refined-first.json')['cases'],r))
report="""# Role B independent verification

**Needs Role A repair.** The refined classical implementation earned 1.0 twice with identical scores on every pair. The original classical control failed only two mean limits. These independent workloads leave too much margin to certify discrimination. This finding applies to the frozen suite and does not establish that the public limits alone cause the problem.

## Blind review and design

All eleven public hashes matched the handoff. No identifying provenance, internal paths or URLs were found. The authorized ARM64 imaging GPU base inherits root. The CUDA dot product and attention displacement reduction, spatial transformer and scaling and squaring correspond to the upstream kernel and models_cuda_diff.py. The public contract specifies the direction, masks, quantile, boundary conditions and reduction rules. No unresolved scoring ambiguity was found.

I moved the preexisting tests aside unread and froze the new suite before oracle execution. An initial Harbor run failed on an unstable whole-library hash. Recompiling unchanged CUDA source yielded different shared object bytes and identical device code. I replaced that check with a hash of .nv_fatbin and retained all three required source hashes. The final manifest is b-controls/freeze.sha256. The workloads and limits stayed fixed throughout.

Six equally weighted regimes each contribute two subjects. They cover MR bias, respiratory CT motion, thick-slice MR with 16 and 56 voxel boundaries, CT streaks, focal MR contrast changes and noisy CT. Independent seeds drive tissue inclusions, multiscale texture, contrast, noise and deformation phases. A padded material atlas supplies both acquisitions. Inverse iteration checks the residual below 1e-9 voxel. Ground truth self-tests gave zero tissue, interface and volume errors. A reflected grid gave determinant −1 and opposing translations gave zero cycle and bending.

The parent keeps targets and labels while a fresh isolated worker runs the audited decoder on CUDA. It checks native launches, tensor validity, mutation and zero-mode sensitivity through the installed schedule. The parent checks field length and finiteness, computes float64 metrics and tests positive Jacobians everywhere. Invalid submissions, missing outputs and timeouts fail closed. The resource estimate sums worker peak RSS and peak PyTorch reserved memory conservatively. This is a process estimate, not whole-system accounting. The same-container verifier assumes the contract's prohibitions on tampering and caller inspection.

## Controls and native runs

| Run | Pass | Fail | Reward | Harbor verification seconds |
|---|---:|---:|---:|---:|
"""+'\n'.join(rows)+"""

Counts include 12 pair checks and one mandatory aggregate check. Both final Harbor 0.28.0 Docker jobs completed with zero errors. The 600 s timeout exceeds 98 times the oracle verification time. Other controls used offline GPU Docker with the same tests. Round zero has no prior winner.

The starter raises NotImplementedError. The independent center-of-mass substitution is rejected by the pyramid hash. Naive local pooling misses every mean limit. The first classical control couples two patch SSD heads with symmetric optical flow, inverse consistency and diffusion. It passes all pair caps but misses mean tissue and interface accuracy. The refined control uses replicated borders, a match bias against padding, local residual detrending and revised force and smoothing weights. Both classical controls execute 156 native calls. The refined one passes all six families and the mean. Reproduce with b-controls/run.sh strong-refined.

## Continuous limits

Headroom is (limit − oracle) / limit. Worst means the maximum over the twelve pairs for each implementation independently.

| Metric | Reduction | Oracle | First classical | Refined | Limit | Oracle margin |
|---|---|---:|---:|---:|---:|---:|
"""
def value(c,k,w):
    return max(x['scores'][k] for x in c[:-1]) if w else c[-1]['scores'][k]
details=[]
for k,m,h in zip(o[-1]['scores'],[.555,.93,.104,.0182,.0302],[.84,1.37,.138,.0265,.0363]):
    for w,lim in enumerate([m,h]):
        x,y,z=[value(c,k,w) for c in [o,data['strong-competent-baseline'],r]]
        assert z<=lim and x<=.85*lim
        report+=f"| {k} | {['mean','worst'][w]} | {x:.9f} | {y:.9f} | {z:.9f} | {lim} | {100*(1-x/lim):.2f}% |\n"
        details.append(f"{k} {['mean','max'][w]} {x}/{z}/{lim}")
report+='\n'
for name,c in [('Oracle',o),('Refined',r)]:
    report+=f"{name} minimum determinant {min(x['min_det'] for x in c[:-1]):.8f}, peak reserved {max(x['reserved'] for x in c[:-1])} bytes, combined estimate {max(x['reserved']+x['rss'] for x in c[:-1])} bytes.\n\n"
report+="The smallest oracle margin across the ten accuracy and regularity limits exceeds the preferred 15–24% range. Recalibrate motion complexity and acquisition variation against both full implementations before another independent review. Preserve the physical definitions and rerun both native jobs.\n"
(a/'B-REPORT.md').write_text(report)
(a/'B-STATUS.json').write_text(json.dumps(dict(status='needs_a_repair',defects=['STRONG_BASELINE_PASSED: strong-refined earned 1.0 twice, 13/13. Oracle/refined/limit in frozen suite. '+', '.join(details)]),indent=2)+'\n')
