from pathlib import Path
import json,ast
a=Path(__file__).resolve().parent
logs=a/'evidence'
t=a.parents[1]/'tasks'/a.name
seed=json.loads((a/'seed_spec.json').read_text())
def evidence(name):
    lines=(logs/(name+'.log')).read_text().splitlines()
    rows=[json.loads(s) for s in lines if s.startswith('{')]
    return rows, float(lines[-3]),int(lines[-2].split()[1]),int(lines[-1].split()[1])/1000
def frac(x,y):
    return (1-x/y)*100
def vector(v):
    return ' / '.join(f'{x:.8g}' for x in v)
conf={}
for node in ast.parse((t/'tests/verify.py').read_text()).body:
    if isinstance(node,ast.Assign) and node.targets[0].id in ('POOL','MAXIMUM'):
        conf[node.targets[0].id]=ast.literal_eval(node.value.args[0])
axes=['Kernel','Fields','Sensitivity','Plan discrepancy','Target','Burden']
out=['''# Round 0 engineering report

## Fit and execution

The supplied source snapshot has a real seeded dose compression kernel and a lifted constrained fluence optimization model. The source mapping and license identifier are in PROVENANCE.md. The task keeps the upstream split and the model branches for target overdose, underdose, organ penalties, neighboring beamlets, dose maxima, volume means and the auxiliary equality. The local case adapter replaces patient access and the commercial stack. The CPU base supplies NumPy, SciPy, scikit-learn, CVXPY and Clarabel. No downloads or accelerator are required.

The model starts from a dense voxel by beamlet array. Twelve three-dimensional settings alternate seven-field thoracic and nine-field pelvic analogues with 1600 disjoint stratified samples and 245 or 315 beamlets. Site-specific fractionation, sheared target ellipsoids, competing organ offsets, nonuniform gantry spacing, fan divergence, heterogeneous attenuation, field-dependent shifts, varying penumbra and two diffuse scatter scales change which columns matter. The exact regime tuples are in tests/anatomy.py. These are research phantoms and synthetic acceptance limits. No dose engine validation, patient care, leaf sequencing or clinical equivalence is implied.

The parent loads only the hashed framework prefixes. It calls the adapted split on each A and retains its exact CSR support. Initial factors set the residual seen by calibration. Slots and the two rank-eight arrays are the entire transmission budget. Two separate worker processes with different unprivileged IDs import the submitted extensions. The parent, container and agent remain root. The second process receives metadata and replacement arrays alone. The verifier uses fixed sizes, checks numeric types and rejects nonfinite values. It scores the submitted plan by assigning the lifted variables in the original modeling branches twice, on the submitted operator and on dense truth. The shape-only smoke deliberately accepts an empty starter. An unrelated standalone optimizer is never called. This boundary enforces the intended numerical interfaces, without claiming to sandbox hostile root code.

## Coupling and oracle

The field modes measure response to independent field loading, aperture concentration and signed tilts. The transpose tests measure organ mean and first-moment sensitivities. Sparse coefficients can change but their locations cannot. A plan alone cannot certify the operator, and accurate transfer on average cannot rescue a bad target tail, organ limit or treatment plan. The six pooled caps and twelve sets of individual caps apply simultaneously. The public contract fixes axes, grid edges, field order, fraction scaling, volume weights, ties, normalization and numerical tolerances.

The reference initializes by fitting the unknown background over the fixed support, solves a constrained fluence problem, then jointly optimizes sparse amplitudes and both factor blocks against kernel, forward, adjoint and plan errors. Low-dimensional spectral block preconditioning balances their gradients. It updates the plan anchor between two limited-memory quasi-Newton solves. The resulting fluence is checked for plan discrepancy and an additional joint refinement is performed when necessary. The delivery stage solves independently using the final calibrated representation and a small dose reserve. The strong control also has the complete measurement banks, masked weighted decomposition, plan feedback, bounded primary-coefficient optimization and the same constrained planner. It fixes its factors during the final sparse refits. This separates the effect of joint optimization from the ability to generate safe fluence.

## Reproduction

Run `./run.sh` in this directory from an ARM64 Docker host with the authorized base. The image tag is `bmebench-a-bme-132-medicalphysi-compressed-radiothera:dev`. The scored runs use automatic container removal, disabled networking, two CPUs and a 3 GiB memory limit with no extra swap in run.sh. The final image ID and complete measurements are in evidence/. Independent verification changes only the generator seed, from 83321 to 37641029. It resamples voxel clouds, volumes, anatomy and field angles within the same 12 stress families. Both suites were run twice after freezing the reference. There is no empirical claim about a blind frontier agent run.

Run `./extra-checks.sh` after building and `python3 report.py` after the run scripts finish. Remove the temporary dev image after the checks. The separate upstream audit mounted the original compression function read-only and compared its outputs with the adapted split on one phantom of each site. CSR values, indices, pointers and both factors were bit-identical. The extra standalone optimizer also independently produced finite nonzero fluence on both. See evidence/upstream.txt and audit_upstream.py.

The separate `audit_contract.py` recomputes all six metrics and all five safety quantities with direct dense multiplication, explicit per-panel and per-region loops, volume means and grid differences for 12 random fluences. Its absolute comparison tolerance was 1e-12. See evidence/audit.txt.

| Oracle run | Reward | Peak MiB | Elapsed seconds |
|---|---:|---:|---:|''']
summaries=[]
times=[]
for suite in ('dev','independent'):
    first=evidence(suite+'1')[0]
    for i in (1,2):
        name=suite+str(i)
        rows,r,peak,time=evidence(name)
        assert len(rows)==13 and rows==first and r==1 and peak<3*2**30 and time<120
        times.append(time)
        out.append(f'| {name} | {r} | {peak/2**20:.2f} | {time:.3f} |')
    summaries.append(first)
out.append(f'''
Elapsed times include container startup, both smoke runs, solution installation and verification. The 600 second external timeout allows approximately {600/max(times):.2f}× the slowest measured total. Both pairs yielded identical per-case and aggregate numerical records.

## Continuous gates

Headroom is 100 × (limit − measured) / limit. Worst means the highest measurement among all twelve cases, independently for each axis.

| Axis | Gate | Limit | Dev | Margin | Independent | Margin |
|---|---|---:|---:|---:|---:|---:|''')
for field,limits in [('pooled',conf['POOL']),('worst',conf['MAXIMUM'])]:
    for i,key in enumerate(axes):
        d,u=[s[-1][field][i] for s in summaries]
        cap=limits[i]
        assert all(15 <= frac(measure,cap) <= 24 for measure in (d,u))
        print(key,field,frac(d,cap),frac(u,cap))
        out.append(f'| {key} | {field} | {cap} | {d:.9g} | {frac(d,cap):.2f}% | {u:.9g} | {frac(u,cap):.2f}% |')
out.append('''
## Hard gates

Coefficient shapes, rank, storage support, data sign, finite values, nonempty plan and intensity box were checked on every case. Reported storage is the count of real coefficients divided by dense size, excluding sparse indices. Safety excess is normalized by the prescription. Minimum target and coverage use the full matrix.

| Suite | Cases safe | Max excess on B / A | Minimum target | Lowest V90 | Minimum predicted dose | Coefficient share |
|---|---:|---|---:|---:|---:|---|''')
for title,rows in zip(('Development','Independent'),summaries):
    tests=list(zip(*(row['safety'] for row in rows[:-1])))
    storage=[row['storage'] for row in rows[:-1]]
    out.append(f'| {title} | {sum(r["safe"] for r in rows[:-1])}/12 | {max(tests[0])} / {max(tests[1])} | {min(tests[2]):.6f} | {min(tests[3]):.6f} | {min(tests[4]):.6f} | {min(storage):.2%}–{max(storage):.2%} |')
out.append('''
## Mechanical controls

The private a-controls directories contain installation scripts. The untouched engine and an independent dense convex program installed outside the engine leave the empty starter plan in effect. Static uses the initial factors with the same constrained planner. Weighted completion uses two-sided spectral weighting, twelve support updates per fit and plan feedback. The strong variant adds two bounded primary refits and re-solves the plan. No baseline gets a different threshold or scoring procedure.

| Control | Reward | Safe cases | Pooled misses | Cases missing 2+ individual ceilings | Seconds |
|---|---:|---:|---|---:|---:|''')
controls=['nop','standalone_bypass','decoupled_or_static','weighted_completion','strong_competent_baseline']
tables=[]
for name in controls:
    rows,reward,peak,elapsed=evidence(name)
    assert reward==0
    if not rows:
        assert 'fluence outside box or empty' in (logs/(name+'.log')).read_text()
        out.append(f'| {name} | 0.0 | invalid | empty plan | unscored | {elapsed} |')
        continue
    cases=rows[:-1]
    pooled=rows[-1]['pooled']
    failed=sum(len(c['misses'])>=2 for c in cases)
    misses=', '.join(k for k,v,l in zip(axes,pooled,conf['POOL']) if v>l)
    out.append(f'| {name} | 0.0 | {sum(c["safe"] for c in cases)}/12 | {misses} | {failed} | {elapsed} |')
    tables.append('| '+name+' | '+' | '.join(f'{v:.9g}' for v in pooled)+' |')
assert name=='strong_competent_baseline' and failed>=4 and len(misses.split(','))>=2
out.extend(['','| Control means | '+' | '.join(axes)+' |','|---|'+('---:|'*6),*tables])
out.extend(['','| Strong control regime (zero based) | Safety | Missed individual ceilings |','|---:|---|---|'])
for c in cases:
    out.append(f'| {c["case"]} | {"pass" if c["safe"] else "fail"} | {", ".join(c["misses"])} |')
out.append('''
## Calibration trail

The first two development variants passed both repetitions but a maximum-relative split made the tail sensitive to one discretized peak. At seed 51297043 the worst kernel had 13.94% margin on its original cap, and raising this one cap alone left several individual gates with less than 15% margin at seed 64123797. Logs of these pilots are in calibration/ and calibration2/. The final generator expresses a fixed physical cutoff of 0.033 Gy per unit through the original percentage API, so dense voxel sampling of a single peak no longer alters the cutoff. All cases retain the original tissue and field distributions. The reference gained a final recalculation and conditional refinement. The four pooled operator limits were recalibrated for the changed cutoff. All four of their worst-case caps were tightened. The revised development results are in calibration2/physical-*.log. The final ceilings were fixed before running the untouched seed.
''')
(a/'A-REPORT.md').write_text('\n'.join(out))
status=dict(status='ready_for_b',task_id=a.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,
            repo_url=seed['repo_url'],commit_sha=seed['head_sha'],
            real_system_mechanisms=['photon voxel-beamlet influence compression','field transfer and volume-weighted adjoint sensitivity','constrained fractionated fluence optimization','full-dose recalculation and target coverage checks'],
            wrong_controls_failed=len(controls),strong_baseline_failed_regimes=failed)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
