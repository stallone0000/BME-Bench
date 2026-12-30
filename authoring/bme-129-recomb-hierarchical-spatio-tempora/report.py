import json,sys,hashlib,re,os,runpy
from pathlib import Path
a=Path(__file__).resolve().parent
seed=json.loads((a/'seed_spec.json').read_text())
t=a.parents[1]/'tasks'/seed['task_id']
limits=runpy.run_path(str(t/'tests'/'limits.py'))
pool=limits['POOLED']
worst=limits['WORST']
names='Short Archive Change System Missing Motion'.split()
def run(n):
    txt=(a/'runs'/(n+'.log')).read_text()
    stats={k:float(re.search('^'+k+' (.*)$',txt,re.M)[1]) for k in ['elapsed_ms','memory_peak','reward']}
    for line in txt.splitlines():
        if line.startswith('{'):
            stats.update(json.loads(line))
    return stats
controls=['nop','standalone_bypass','decoupled_or_static','direct_map','strong_competent_baseline']
data={n:run(n) for n in controls+['oracle1','oracle2']}
oracle=data['oracle1']
strong=data[controls[-1]]
assert all(data[n]['reward']==0 for n in controls)
assert all(data[n]['reward']==1 for n in ('oracle1','oracle2'))
for k in ('regimes','pooled','worst','violations'):
    assert oracle[k]==data['oracle2'][k]
assert len(oracle['regimes'])==12
qual=sum(v>=2 for v in strong['violations'])
assert qual>=4 and sum(x>y for x,y in zip(strong['pooled'],pool))>=2
slow=max(data[n]['elapsed_ms'] for n in ['oracle1','oracle2'])/1000
assert slow<=120 and max(s['memory_peak'] for s in data.values())<=3*2**30
out=[]
def line(s=''): out.append(s)
line('''# Role A verification report

## Design and execution

The paper's motivating question is whether a representation preserves functional connectivity within and across systems as well as temporal changes. The task inverts a compact frozen version of the encoder. A reconstruction must explain activations of long overlapping windows and recover fast changes between shorter windows. This is an engineering extension of the paper. The benchmark makes no claim about downstream diagnostic accuracy.

The full article and repository mapping are in PROVENANCE.md. The private links point directly to the prefetched artifacts. The upstream files were read only. The supplied ARM64 base includes CPU PyTorch, SciPy, NumPy and einops. Reference kernels and a vectorized one-state specialization remove the need for CUDA extensions. The task uses the CPU exception in the seed instructions and has no GPU reservation.

Each of 12 deterministic runs contains 16 calibrated components in four systems. The BOLD sources combine a slow process, a coherent oscillation, short-scale fluctuations and independent residuals. Residual sample gaps enter the temporal covariance. Common system signals, varying signed cross-system coupling and component amplitudes produce dynamic sample correlations. Long windows undergo spatial leakage and background plus time-varying rank-one residual motion contamination. The acquisition stores two noisy incomplete activation arrays, exact packet means and population deviations, and noisy decimated pilots. Settings vary jointly across the runs. The table uses one-based IDs in grader order. Period and coherence are in nominal TRs.

| ID | Packets × samples | Long width | Period | Coherence | Leakage | Background strength | Acquisition variation |
|---|---|---|---|---|---|---|---|''')
src=(t/'tests'/'phantoms.py').read_text()
import ast
sites=ast.literal_eval(src.split('SITES = ')[1].split(']')[0]+']')
for i,(p,l,w,period,tau,slowfrac,leak,phys,sig,keep,kind) in enumerate(sites,1):
    desc=dict(drift='gradual drift',spin='alternating motion',switch='rapid coupling reversal',stripe='structured band loss',burst='central frame loss burst')[kind]
    line(f'| {i} | {p} × {l} | {w} | {period} | {tau} | {leak} | {phys} | {desc} |')
line('''
## Upstream execution and audit

The two archive scales and the missing-activation score both call the same authenticated Encoder. Its two strided projections use PatchEmbedSpatioTemporal. Each stage uses the original positional channel pairs, the grouped row partition, its reversal and the component shift. It applies gated state transitions to forward and reversed groups and temporal sequences, with an additional row-reset branch. The temporal inverse sign is corrected. Changing the frozen source fails verification. In a private Docker check, check_operators.py loaded the original selective_scan_ref from the read-only upstream mount and compared 10 × 64 × 4 values. The maximum absolute difference was 1.342e-7 against the upstream float32 path. Both positional round trips stayed within 8.89e-16, the grouping round trip was exact, and the two-stage directional gradient differed from a central difference by 1.19e-11. See runs/operators.log.

The oracle fills both existing modules. It conditions a temporal prior on packet means and pilot samples. A relaxed fit in the remaining covariance subspace estimates centered BOLD contrasts and residual motion powers jointly through the instrument. A continuation fit restores exact packet moments and temporal precision. Within-packet Gram factors enforce sample rank. The archive fit competes with stabilization of fast changes because many different packet trajectories yield nearly the same long windows. System pooling tests coherent error, the missing-code score tests generalization beyond the observed entries and the power score prevents fitting motion as neural correlation.

A separate scoring process regenerates truth from raw BOLD via direct Pearson correlations and verifies the two window outputs by within-packet scatter plus between-packet scatter. It requires feasible rank, unit diagonals, symmetry, PSD, finite bounded outputs and agreement to 1e-7. The worker only receives records as input. No clinical material or learned checkpoint is required. The verifier is an offline test harness in the shared container and assumes compliance with the prohibition on accessing grader files.

## Quality gates

Each score is an RMS error. Margin is 100 × (limit − score) / limit. The final column also gives the two margins relative to the achieved errors for comparison. No rounded values are used for grading.

| Axis | Pooled | Limit | Margin | Maximum | Limit | Margin | Relative to result, pooled / maximum |
|---|---:|---:|---:|---:|---:|---:|---:|''')
for i,n in enumerate(names):
    x,y=oracle['pooled'][i],oracle['worst'][i]
    m=[100*(1-x/pool[i]),100*(1-y/worst[i]),100*(pool[i]/x-1),100*(worst[i]/y-1)]
    assert min(m)>=15 and max(m)<=24
    line(f'| {n} | {x:.9f} | {pool[i]} | {m[0]:.2f}% | {y:.9f} | {worst[i]} | {m[1]:.2f}% | {m[2]:.2f}% / {m[3]:.2f}% |')
line('''
Both oracle runs passed the frozen instrument and interface checks, all 12 physical feasibility checks, all 72 per-regime ceilings and all six pooled ceilings. These are hard binary gates. The unrounded JSON score lines matched byte for byte.

## Final Docker controls

The image was built with `docker build -t bmebench-a-bme-129-recomb-hierarchical-spatio-tempora:dev environment` from the task directory. The private check.sh uses a new container with --rm, --network none, --memory=3g and --cpus=2 per run. Tests and the selected solution are mounted read-only. Verification time includes interpreter startup and both processes. Peak is cgroup memory. The smoke test also passed. The gate used direct Docker runs, with no Harbor agent trial.

| Implementation | Reward | Pooled violations | Regimes failing any | Regimes failing ≥2 | Seconds | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|''')
for name,d in data.items():
    if 'violations' in d:
        values=[sum(x>y for x,y in zip(d['pooled'],pool)),sum(v>0 for v in d['violations']),sum(v>=2 for v in d['violations'])]
    else:
        values=['entry failed','—','—']
    line(f"| {name} | {d['reward']} | "+' | '.join(map(str,values))+f" | {d['elapsed_ms']*.001:.3f} | {d['memory_peak']/2**20:.2f} |")
line(f'''
The 600 s timeout is {600/slow:.2f}× the slower clean verification. Both clean runs are below 120 s and 3 GiB. VRAM use is zero. See build.log and runs/*.log for detailed evidence.

* nop leaves the entry points untouched. standalone_bypass runs an independent cubic-spline example and produces all four array shapes outside the modules. Both fail at the unimplemented integrated entry.
* decoupled_or_static uses covariance interpolation of packet means, normalized packet Gram matrices and nominal power.
* direct_map uses an exact temporal precision penalty, pilot likelihood, nonlinear archive fit and packet-rank constraints at fixed nominal motion power. It isolates the cost of omitting the time-varying nuisance estimate.
* strong_competent_baseline conditions the full kernel on both means and pilots, then uses a joint 360-iteration L-BFGS-B fit of normalized BOLD factors and bounded motion parameters. It differentiates through both scales and scanner, accounts for erasures and observation noise and uses calibrated first- and second-difference regularization. The same verified window contract applies. The strong control failed {qual} regimes on at least two axes each.

| Strong control | Short | Archive | Change | System | Missing | Motion | Failed limits |
|---|---:|---:|---:|---:|---:|---:|---|''')
for label,scores,limits in [('Pooled',strong['pooled'],pool)]+[(str(i),s,worst) for i,s in enumerate(strong['regimes'],1)]:
    failed=', '.join(n for n,v,b in zip(names,scores,limits) if v>b) or 'none'
    line('| '+label+' | '+' | '.join(f'{x:.8f}' for x in scores)+' | '+failed+' |')
line()
(a/'A-REPORT.md').write_text('\n'.join(out))
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['Windowed Pearson connectivity from censored BOLD','Hierarchical spatial, component and temporal state scans','Symmetric spatial and reversible temporal positional transforms','Joint motion covariance and rank-constrained connectivity recovery'],wrong_controls_failed=len(controls),strong_baseline_failed_regimes=qual)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
