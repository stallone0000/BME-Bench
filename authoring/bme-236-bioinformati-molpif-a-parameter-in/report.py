from pathlib import Path
import json,re,hashlib
base=Path(__file__).resolve().parent
root=base.parent.parent/'tasks'/base.name
spec=json.loads((base/'seed_spec.json').read_text())
assert spec['task_id']==base.name
pooled=(.00621,.0485,.0382,.01515)
caps=(.00875,.0625,.0458,.01875)
def log(name):
    text=(base/'logs'/(name+'.log')).read_text()
    lines=text.splitlines()
    real=re.search(r'real\s+(\d+)m([\d.]+)s',text)
    elapsed=int(real[1])*60+float(real[2])
    metrics=[l for l in lines if l.startswith(('group ','pooled ','worst '))]
    return lines[-2],elapsed,int(lines[-1]),metrics
def row(line): return list(map(float,line.split()[-4:]))
def miss(vals,c): return ''.join(k for k,v,t in zip('XYBR',vals,c) if v>t) or '—'
def fmt(x):return ', '.join(f'{v:.8f}' for v in x)
digest=hashlib.sha256((root/'environment/CONTRACT.md').read_bytes()).hexdigest()
seeds=tuple(int(digest[i:i+8],16) for i in (0,8,16))
grade=(root/'tests/grade.py').read_text()
assert (base/'heldout.py').read_text()==grade.replace('SEEDS = (424169, 2145145417, 221998125)',f'SEEDS = {seeds}')
audit=(base/'logs/repair-audited').read_text()
assert audit.startswith(digest) and 'All eight limits match' in audit and '48 corruptions rejected' in audit
txt=f"""# Role A repair report

## Blind pre-check resolution

Role B found one disagreement. The contact definition in CONTRACT.md now uses exp(−0.5 (d−3.5)²), with d measured in Å. Both the protected reconstruction path and the private grader already used zero-based radial channel 10, centered at 3.5 Å. The oracle consumes the tensor passed by reconstruction. The repair preserves the upstream operators, protected digests, solution, case losses and both contact limits. There was no C report.

The private regression in check_contacts.py injects Role B’s three-pose posterior and eight fixed particles. The graded R error is 0.00016641516204646, agreeing with direct NumPy arithmetic. The former 4 Å expression gives 0.169186213791965. A second probe exercises multiple pocket centers, coincident points and the far tail. Maximum absolute tensor discrepancy across both probes was 5.05e−29. The same check compares all eight public caps to the grader. Run `bash check_repair.sh` after building the dev image. See logs/repair-audited and PUBLIC-HANDOFF.md for the audited contract digest and public manifest.


## Scope and engineering

Stage 0 passed for the masked denoising step. See PROVENANCE.md for the article, pinned code and differences from learned generation. The task is an offline conditional molecular reconstruction and compression problem. It uses one real protein–ligand complex. Generalization here concerns independent observation and geometry draws. It does not measure transfer to new receptors, disease cohorts, or drug efficacy.

The public core preserves the coordinate and Dirichlet updates from bfn_base.py, the random-mask branch and prediction interface adapted from pif4sbdd.py, the element/aromaticity map and the radial operator. In every verification, the protected observe method produces the observations, including exact clamping. The worker calls reconstruct, which evaluates the radial basis and the two required extensions. The verifier separately computes the uncertainty targets, using the upstream KL and radial kernels to grade. Digest checks pin the shared scientific code and driver. The unmodified model raises even when a functioning standalone estimator is present. Verification uses separate processes in one root container as required by Harbor. It relies on the contract prohibiting test access. There is no separate OS sandbox.

The anonymous numerical fixture retains 63 heavy atoms, 71 covalent edges and 319 local protein centers. The twelve masks and axes are in tests/fixtures.py. They cover terminal phenyl rotation, heterocycle orientation, ether and amide torsions, single-arm and disjoint regions, branched alkyl motion and partial ring masking. For each axis, the movable side is a complete connected branch. The private generator screens close approaches to the remaining molecule and pocket relative to the supplied pose, then samples five torsional poses. A 16-site pocket neighborhood, random rigid orientation, new atom and observation order, time, scale, prior and paired draws define each case. Every returned particle indexes one entire conformer. The test enforces connectivity, anchored stereogeometry, identity and inventory, without assuming the input is a clinically validated or relaxed pose.

## Reference and checks

Each of 2,016 cases has 13 or 14 free atoms. At maximum size there are 435,891,456,000 indexed pose/assignment combinations before choosing an ensemble. The joint density factors by assignment conditional on pose. The oracle retains normalization across poses after stabilizing Gaussian and Dirichlet log weights. Subset sums in C++ produce joint occupancy, with separate sums over all remaining atoms for each covalent edge. Sampling from suffix sums initializes eight particles. A count table handles nonlinear type divergence. Incremental coordinate, contact and edge residuals allow three seeded annealing runs with whole-pose changes and within-particle transpositions. All terms share a single equal-weight ensemble.

The grader recomputes posterior truth in its own process from private inputs. Its finite-sum kernel and the oracle use the same implementation. To check for shared errors, validate.py independently enumerated all 5 × 6! hypotheses using full torch distribution log densities on one reduced case per group. Maximum absolute difference was 8.45e−14. check_outputs.py verified full-size occupancy, degree and particle invariants, including order invariance, and rejected 48 corrupted submissions (logs/repair-audited).

The 2e−6 entrywise probability check, finite ranges, integer pose domain and exact bijections are hard gates. The four final oracle runs satisfied every such check in every case. They have no percentage slack. Oracle and both numerical controls passed the dense audits. Type errors are predicted-to-target Dirichlet KL. Coordinate, contact and edge errors use squared norms. The public contract specifies dispersion normalization, expected values, bounds, ties, units, time, precision and grouping. No temporal history or padding applies.

## Final Docker verification

Built the environment with the requested development tag on the authorized ARM64 base. All trials used fresh auto-removed containers, network disabled, two CPUs, four thread limits of two, 3 GiB hard memory and swap-inclusive limits, zero GPU. The installed Harbor task loader accepted the configuration. These were direct Docker runs of the real solve and test entrypoints. No frontier-agent trial or full Harbor job was run.

The original 56-case groups gave worst type losses of 0.05735722 on seed 424169, 0.05128790 on 2145145417 and 0.05951141 on 221998125. The second seed gave 25.88% headroom at 0.0692. A provisional 0.06748 limit then gave just 11.81% on the third seed. No fixed limit could keep these individual batches in the 15–24% range. All three batches therefore contribute equally to the development suite. Each of the 12 original groups now contains 168 cases. The type group cap is 0.0625. All other caps remain unchanged. Early 56-case trials in logs/dev-repair*, fresh-repair* and fresh-post* are calibration evidence only.

For the final unseen suite, verify.sh takes the first three nonoverlapping 32-bit words of the frozen contract SHA-256 in big-endian order, giving {seeds}. Only the three seeds change. The grader averages all 168 errors per axis within each regime before applying the group limits, then averages the twelve means. Each suite ran twice. All 12 group vectors, pooled results and maxima matched exactly within each pair. Reproduce with `./verify.sh dev-expanded1 dev-expanded2 fresh-expanded1 fresh-expanded2`. The measured margins apply to those suites. Arbitrary other draws can vary.

| Suite | Rewards | Seconds, verifier | Peak bytes, cgroup | Timeout factor (slowest) |
|---|---|---|---|---|
"""
values=[]
for name,pattern in [('Development','dev-expanded'),('Unseen','fresh-expanded')]:
    x,y=[log(pattern+str(i)) for i in [1,2]]
    assert x[0]==y[0]=='1.0' and x[3]==y[3] and len(x[3])==14
    group_rows = [row(line) for line in x[3][:12]]
    assert [max(axis) for axis in zip(*group_rows)] == row(x[3][-1])
    assert all(abs(sum(axis)/12 - result) < 1e-14 for axis, result in zip(zip(*group_rows), row(x[3][-2])))
    assert max(x[1],y[1])<=120 and max(x[2],y[2])<=3*1024**3
    txt+=f'| {name} | 1.0, 1.0 | {x[1]}, {y[1]} | {x[2]}, {y[2]} | {600/max(x[1],y[1]):.1f}× |\n'
    values.append(list(map(row,x[3][-2:])))
txt+="""
Each cell gives the measured loss and headroom as 100 × (limit − loss) / limit. Worst means the largest group mean per axis. Every individual group was checked against its cap.

| Lock | Axis | Limit | Development | Unseen |
|---|---|---:|---:|---:|
"""
for j,limits in enumerate((pooled,caps)):
    for i,axis in enumerate(['Coordinate X','Type Y','Bond B','Contact R']):
        line=['Pooled' if not j else 'Worst',axis,str(limits[i])]
        for v in values:
            a=v[j][i]
            percent=100*(1-a/limits[i])
            assert 15<=percent<=24
            line.append(f'{a:.8f} ({percent:.2f}%)')
        txt+='| '+' | '.join(line)+' |\n'
txt+="""
## Mechanical controls on the full development suite

Reproduce the controls with `./verify.sh nop standalone_bypass decoupled_or_static strong_competent_baseline`. The static solver computes exact posteriors but replicates the pose with highest posterior probability and a Hungarian consensus mapping. The strong solver gets the full exact joint and edge inference, draws 1,536 posterior assignments per case, uses greedy ensemble construction and three starts with up to eight coordinate-exchange sweeps over the full candidate bank. It evaluates all four losses including nonlinear type counts. It passes the probability gates. Its restricted candidate set misses simultaneous geometric and topology targets. This evidence measures those controls only.

| Control | Reward | Pooled losses X, Y, B, R | Pooled misses | Groups missing ≥2 limits | Verifier seconds |
|---|---:|---|---|---:|---:|
"""
for name in ['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']:
    r,s,peak,metrics=log(name)
    assert r=='0.0' and peak <= 3*1024**3
    assert len(metrics)==(0 if name in ('nop','standalone_bypass') else 14)
    if not metrics:
        assert 'NotImplementedError: conditional joint mass' in (base/'logs'/(name+'.log')).read_text()
        txt+=f'| {name} | 0.0 | upstream method unimplemented | — | — | {s} |\n'
    else:
        scores=row(metrics[-2])
        bad=[miss(row(l),caps) for l in metrics[:12]]
        count=sum(len(code)>=2 for code in bad)
        assert count>=4 and len(miss(scores,pooled))>=2
        txt+=f'| {name} | 0.0 | {fmt(scores)} | {miss(scores,pooled)} | {count} | {s} |\n'
txt+="""
Strong baseline by regime, with failed axes against the per-group caps.

| Regime | X | Y | B | R | Misses |
|---|---:|---:|---:|---:|---|
"""
for i,l in enumerate(metrics[:12]):
    txt+='| '+str(i+1)+' | '+fmt(row(l)).replace(', ',' | ')+' | '+bad[i]+' |\n'
txt+='\nThe status counts only groups missing at least two axes. All raw scores and failure exceptions are retained in the private logs.\n'
(base/'A-REPORT.md').write_text(txt)
status=dict(status='ready_for_b',task_id=spec['task_id'],subdomain=spec['subdomain'],stack=spec['stack'],gpu_required=False,repo_url=spec['repo_url'],commit_sha=spec['head_sha'],real_system_mechanisms=['masked Gaussian and Dirichlet molecular observations','exact joint atom correspondence and bond probabilities','fixed-scaffold torsional ensemble compression','receptor contact and atom-type uncertainty preservation'],wrong_controls_failed=4,strong_baseline_failed_regimes=count)
(base/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
