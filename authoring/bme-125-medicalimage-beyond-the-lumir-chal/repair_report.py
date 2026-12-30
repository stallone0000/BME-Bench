from pathlib import Path
import json,re
import statistics
root = Path(__file__).resolve().parent
d = root/'evidence/repair/verified'
axes = ('landmark','surface','overlap','volume','cycle','bending')
pool = (1.4,2.61,.125,.5,.0225,.86)
each = (1.74,3.24,.15,.596,.0277,.93)
def rows(run):
    return json.loads((d/run/'results.json').read_text())['cases']
def log(run):
    return (d/(run+'.log')).read_text()
def metrics(run):
    if run.startswith('dev'):
        return [[float(x) for x in line.split()[2:8]] for line in log(run).splitlines() if line.startswith('case ')]
    return [[row['errors'][k] for k in axes] for row in rows(run)[1:-1]]
def stats(run):
    m,s=re.search(r'real\s+(\d+)m([\d.]+)s',log(run)).groups()
    return 60*int(m)+float(s),int(re.search(r'peak_bytes (\d+)',log(run))[1]),float((d/run/'reward.txt').read_text())
controls = ['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
suites = ['dev','frozen','fresh','holdout']
lines = ['''# Registration repair and Docker verification

The original volume defect was 0.541130573329 on frozen contrast pair 8 at seed 353266. The each-case limit remains 0.596 and its 15% guard is 0.5066. The task image, public text, verifier files and all ceilings remain unchanged. The five checksums in b-controls/frozen.sha256 are verified before replay.

## Physical model and integration

Each input pair depicts skull-stripped structural MRI on a common grid. The independent generator integrates opposite half flows into a common material frame. Cortical folds, a midline cleft, ventricles, deep structures, bilateral tissue classes and texture carry information about pose and remodeling. Acquisition effects include anisotropy, variable tissue contrast, a receive field, blur, noise, phase ghosts and focal intensity changes. The 12 combinations of shape, motion and acquisition cover six families with two pairs per family. Labels, 512 stratified landmarks per direction and material maps stay in the scoring process.

The repaired upstream SpatialTransformer pulls dense channels at voxel centers with border extension. The optimizer uses it for repeated symmetric warps. The retained VecInt.forward exponentiates both signs of the physical estimate after spacing conversion. The frozen worker returns those actual maps. The independent parent checks interpolation, both derivatives, self-composition, integration, tensor validity, determinism and orientation. The original development verifier uses the upstream digital determinant code. The independent verifier uses scalar triple products. The private provenance record maps paper sections and source lines. This is offline instance optimization without training or patient data. These tests establish synthetic engineering performance only.

The previous cosine-domain penalty treated all voxel steps equally. Its spectrum now uses the physical Laplacian normalized to a 4 mm reference step. A stronger final penalty stabilizes local log-volume estimates. That change alone passed the frozen set but gave 0.650567 volume error on a new rotation pair. After coarse alignment the solver now measures agreement of normalized fine texture inside the common support. For reliable texture, it extracts the skew component of a least-squares physical velocity gradient, regularizes the residual, subtracts local intensity bias and reduces the influence of inconsistent or extreme features. Lower correlation retains the broader support and distance descriptors. Only images and spacing drive the estimator.

## Reproduction

Run `bash gate.sh` in this directory, then `bash gate.sh frozenTiming`, `python3 repair_report.py` and `python3 handoff.py`. Remove the dev image after verification. The script uses auto-removed offline Docker containers with two CPUs, a 3 GiB combined memory and swap cap, no GPU and the authorized ARM64 imaging base. Tests are copied into each container so the verifier may set its directory permissions. Raw evidence is under evidence/repair/verified. Wall times include the test script and scoring. Memory peaks come from the container cgroup. No Harbor agent trial was performed in this repair.

The development set is the original 12-pair suite from b-controls/preexisting-tests. Frozen is the independent suite without any edits. Fresh changes the seed base to 873491 and was used to refine the algorithm after its first run. Holdout uses 1627403, selected before the final solver was evaluated on those inputs. Both use the frozen stride 193 and change only the RNG base in a disposable copy.

## Run results

| Run | Reward | Passed checks | Wall s | Peak bytes | Failed pooled axes |
|---|---:|---:|---:|---:|---|''']
times=[]
for run in controls+[s+str(i) for s in suites for i in (1,2)]+['frozenTiming']:
    t,b,r=stats(run)
    assert b < 3<<30 and r==float(run not in controls),run
    if r:times.append(t)
    if run.startswith('dev'):
        assert 'operators OK' in log(run) and log(run).count('safe True')==12
        passed='operators + 12 pairs + pool'
        failed='none'
    else:
        rs=rows(run)
        passed=f"{sum(x['pass'] for x in rs)}/14"
        failed=', '.join(rs[-1]['failed']) or 'none'
    lines.append(f'| {run} | {r} | {passed} | {t:.3f} | {b} | {failed} |')
strong=rows(controls[-1])[1:-1]
n=sum(len(x['failed'])>=2 for x in strong)
assert n>=4
lines.append(f"""
The untouched and standalone controls fail the spatial check. The separate application runs a registration without changing the imported engine. The static control repairs the pull and uses centroid translation. The strong control uses local normalization, a support channel, centroid initialization, three resolutions, 70 symmetric midpoint Demons iterations, fluid and elastic smoothing, a fold-risk check and final Gaussian regularization. It exceeded at least two ceilings in {n}/12 pairs.

| Pair | Family | Strong misses | Oracle volume | Minimum signed determinant |
|---:|---|---|---:|---:|""")
for c,o in zip(strong,rows('frozen1')[1:-1]):
    lines.append(f"| {o['id']} | {o['family']} | {', '.join(c['failed'])} | {o['errors']['volume']:.10f} | {o['min_det']:.8f} |")
assert rows('frozenTiming')==rows('frozen1')
timing=stats('frozenTiming')[0]
case=rows('frozen1')[9]
v=case['errors']['volume']
lines.append(f"""
Pair 8 directional volume errors were {case['directions'][0][3]:.12f} and {case['directions'][1][3]:.12f}. Their mean was {v:.12f}, leaving {100*(1-v/.596):.4f}% headroom. 
The two repeat runs per suite were launched concurrently across suites on a shared 20-core host. The slowest concurrent run took {max(times):.3f} s, leaving {600/max(times):.2f}× against the 600 s Harbor budget. It missed the desired fourfold wall-clock margin under contention. The separate frozenTiming run used the same Docker CPU quota, restricted to the performance cluster (5–9 and 15–19) with no other replay for this task running. It took {timing:.3f} s, giving {600/timing:.2f}× at the Harbor limit and {565/timing:.2f}× at the parent deadline. The independent test files including their internal deadlines remain byte-identical. No affinity is required by the public task.

## Headroom

Each bidirectional case mean is weighted equally. Headroom is 100 × (1 − error / ceiling). The worst column selects the maximum separately for each metric. The development suite sets the binding calibration across the task. Independent suites can have more room on individual measurements. No limits were relaxed or fitted to the independent cases.

| Suite | Metric | Pool | Ceiling | Margin | Worst | Ceiling | Margin |
|---|---|---:|---:|---:|---:|---:|---:|""")
for s in suites:
    m=metrics(s+'1')
    assert len(m)==12 and m==metrics(s+'2')
    if s!='dev':
        assert rows(s+'1')==rows(s+'2')
    for k,col,p,e in zip(axes,zip(*m),pool,each):
        avg,worst=statistics.mean(col),max(col)
        if s=='dev':
            avg=float(re.search(r'^mean (.*) over',log('dev1'),re.M)[1].split()[axes.index(k)])
        else:
            avg=rows(s+'1')[-1]['errors'][k]
        lines.append(f'| {s} | {k} | {avg:.9f} | {p} | {100*(1-avg/p):.2f}% | {worst:.9f} | {e} | {100*(1-worst/e):.2f}% |')
        assert avg<=.85*p and worst<=.85*e,(s,k,avg,worst)
lines.append("""
Both runs of each suite match at reported precision. Frozen, fresh and holdout case records agree exactly, including directions and minimum determinants. The development logs report nine decimals. All discrete checks require zero failures. Both maps in all 12 pairs per suite passed orientation with zero folded volume, and operator and integration checks passed. The public handoff records the anonymous file hashes and retained license notice.""")
(root/'A-REPORT.md').write_text('\n'.join(lines)+'\n')
status=json.loads((root/'A-STATUS.json').read_text())
status.update(status='ready_for_b',strong_baseline_failed_regimes=n,wrong_controls_failed=len(controls))
(root/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
