import json, pathlib, re
a=pathlib.Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
seed=json.loads((a/'seed_spec.json').read_text())
axes=['Position','Excursion','Covariance','Contact']
limits=[.0216,.0219,.0364,.0908,.0340,.0368,.0644,.15]
def parse(name,root='results'):
    content=(a/root/(name+'.log')).read_text().splitlines()
    d={l.split()[0]:l.split()[1:] for l in content if l}
    assert content[-2] in ['0.0','1.0']
    metrics=list(map(float,d.get('pooled',[])+d.get('worst',[])))
    regimes=[list(map(float,d[x])) for x in sorted(d) if re.fullmatch(r'R\d\d',x)]
    return dict(score=content[-2],memory=int(content[-1])/2**20,metrics=metrics,
                digest=d.get('digest',[''])[0],elapsed=float(d.get('elapsed',[0])[0]),regimes=regimes)
oracle=[parse(i) for i in ['dev1','dev2','stress1','stress2']]
for row in oracle:
    assert row['score']=='1.0' and row['memory']<3072 and row['elapsed']<120
    assert len(row['regimes'])==12
    print([round(100*(1-x/l),2) for x,l in zip(row['metrics'],limits)])
    assert all(.15<=1-x/l<=.24 for x,l in zip(row['metrics'],limits))
for a1,a2 in [oracle[:2],oracle[2:]]:
    assert a1['digest']==a2['digest'] and a1['metrics']==a2['metrics'] and a1['regimes']==a2['regimes']
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','forward']
cases=[parse(n) for n in controls]
assert all(row['score']=='0.0' for row in cases)
strong=cases[3]
def failures(values):
    return [ax for ax,v,l in zip(axes,values,limits[4:]) if v>l]
nfail=sum(len(failures(r))>=2 for r in strong['regimes'])
assert nfail>=4 and sum(v>l for v,l in zip(strong['metrics'][:4],limits))>=2
def fmt(xx):return ' / '.join(f'{x:.7f}' for x in xx) if xx else '—'
def label(i):return ('Pooled ' if i<4 else 'Worst ')+axes[i%4].lower()
lines=['''# Round 0 engineering report

## Fit and scope

The pinned implementation and full text support a CPU-only task in the protein flexibility analysis workflow. The input is an ensemble of sampled Cα backbones. The deliverable is a limited archive of actual frames and one common population vector supporting all restraint conditions. Each archive must reproduce mean geometry, local mean excursion, correlated motion and strict nonlocal contact frequencies. This tests a downstream systems extension. It makes no claim to run the full sampling executable, reconstruct atoms, infer binding energy or provide time-resolved molecular dynamics. See PROVENANCE.md for exact source locations.

Each suite has 12 regimes × 24 trajectories × 4 conditions. Each trajectory has three replicas of 60 conformers. Five upstream PDB traces supply the geometry, including contiguous fragments of longer chains. The generator uses graph Laplacian modes, a spatial flexibility envelope, replica shifts and a varying collective coordinate. Local symmetric bond projections constrain deformations. Unequal sampling weights and three sets of one-sided distance penalties change the populations alongside the unbiased state. Per-frame proper rotations and translations remove any common starting frame. These are synthetic flexibility phantoms over real coordinates. The public fixture is a separate eight-site example.

## Integration and reference

The five staged Python modules are the exclusive entry path. SHA-256 checks cover the complete driver, contact and fit helpers and the fixed portions of the two classes. Every case runs the extracted weighted superposition and contact factory, then materializes a selected Trajectory through the retained indexing and header logic. Both replacement methods are necessary. The worker returns frame identity, population and numerical certificates. The separate scorer reconstructs the fits using batched SVD with the opposite product convention, recomputes contacts from pair arrays and checks all summaries against the selected original structures. No solver-supplied score is used.

The reference linearizes the effects of common population changes on the four state observables, including the moving center of the radial profile. It combines the influence matrices across conditions. Inverse downdates eliminate support points, followed by full one-replacement pricing with relaxed populations, 15 deterministic block perturbations and a positive bounded optimization with analytic derivatives of the nonlinear observables. The final populations are renormalized. This is an approximate optimization benchmark without a claim of global optimality.

## Calibration and reproducibility

Headroom is 100 × (limit − measured error) / limit. Each cell shows error and headroom. Values shown are rounded, with full precision logs in results/. Dev seed 8216 and post-freeze unseen seed 3697784315 have independent random fields, replica samples, occupancy, restraints and coordinate frames. Only the master seed differs between the two verifier directories. The same regime definitions and source backbones apply. Earlier stress seeds 416491955 and 3669561365 exposed a narrow worst-case margin. They informed the per-regime ceilings and are excluded from the blind check. Pooled limits stayed fixed. Seed 3528317305 yielded 14.82% worst covariance margin in an intermediate check. The final oracle increases covariance weight by 8% only at the continuous refinement stage. An additional calibration draw (1318511588) still left only 11.82% margin on that regime metric. The worst covariance ceiling was set to 0.0644, with all other ceilings and all pooled limits preserved. Seed 738989959 left 14.49% on worst position. Its limit moved from 0.0335 to 0.0340. The final blind draw followed that freeze.

| Axis | Limit | Dev | Unseen |
|---|---:|---:|---:|''']
for i,lim in enumerate(limits):
    cells=[f'{row["metrics"][i]:.8f} ({100*(1-row["metrics"][i]/lim):.2f}%)' for row in oracle[::2]]
    lines.append(f'| {label(i)} | {lim:.4f} | {cells[0]} | {cells[1]} |')
lines+=['''
All 288 archives per oracle run met the discrete validity gates. Each has exactly k distinct in-range frames, positive mass, normalization error at most 1e−9, finite arrays of the required shapes and maximum absolute certificate error at most 1e−7. Hard checks have no percentage slack. The result digest covers the complete binary output stream, including all summaries.

| Run | Reward | Verify seconds | 600 s factor | Cgroup peak MiB | SHA-256 |
|---|---:|---:|---:|---:|---|''']
for name,row in zip(['Dev 1','Dev 2','Unseen 1','Unseen 2'],oracle):
    lines.append(f"| {name} | {row['score']} | {row['elapsed']:.2f} | {600/row['elapsed']:.1f}× | {row['memory']:.1f} | `{row['digest']}` |")
lines+=['''
## Negative controls

Metric order is position / excursion / covariance / contact. An em dash indicates failure before an archive could be scored.

| Control | Reward | Pooled | Worst | Regimes exceeding ≥2 ceilings |
|---|---:|---|---|---:|''']
for name,row in zip(controls,cases):
    m=row['metrics']
    failures2=sum(len(failures(r))>=2 for r in row['regimes']) if m else '—'
    lines.append(f"| {name} | {row['score']} | {fmt(m[:4])} | {fmt(m[4:])} | {failures2} |")
lines+=['''
* The untouched workspace raises NotImplementedError. The standalone copy implements the full reference in another package and passes smoke there, leaving the graded class methods untouched. It fails at the same boundary.
* Static reduction uses farthest-first coverage and iterated population-weighted structural medoids. It supplies valid profiles and cluster masses.
* The strong solver uses the reference sensitivity model and analytic nonlinear population optimization. It tries 10 weighted starts for each of three geometries (structural, joint feature and squared joint feature), iterates weighted medoid updates, runs best-improvement PAM swaps and keeps the best polished solution across geometries. It lacks the reference's joint support and population exchange pricing.
* The additional forward control chooses frames by the relaxed quadratic gain after refitting active weights, then runs the same true nonlinear refinement. Its pooled failures provide an additional test against greedy moment fitting.

### Per-regime comparison

| Regime | Dev oracle | Unseen oracle | Strong control | Strong ceiling failures |
|---|---|---|---|---|''']
for j,(d,u,b) in enumerate(zip(oracle[0]['regimes'],oracle[2]['regimes'],strong['regimes']),1):
    lines.append(f"| R{j:02} | {fmt(d)} | {fmt(u)} | {fmt(b)} | {', '.join(failures(b)) or '—'} |")
lines+=['''
## Execution audit

The release image uses only the authorized ARM64 base, without package installation. Docker used network none, two CPUs, a 3 GiB memory and swap ceiling and the four requested thread environment variables at 2. The verifier uses one OpenBLAS thread per process to avoid oversubscription. An earlier two-process pilot exceeded 120 seconds under host load. A pilot wrapper was also replaced during execution and failed after scoring. Neither pilot is validation evidence. Final runs used fixed scorer code and the reference methods staged at process start. The Harbor 0.28.0 configuration was parsed locally. Verification used manual disposable Docker containers, not a live frontier-agent trial. Baseline failures are evidence of discrimination, not a guarantee about any particular agent.

Rebuild from the task environment with the assigned development tag. The private verify script accepts dev1, dev2, stress1, stress2 or a control name. The blind verifier copy differs from tests only in SEED. The private audit script regenerates the public manifest. Only results logs feed the numerical tables. The timeout is a safety budget and contributes no accuracy points.''']
(a/'A-REPORT.md').write_text('\n'.join(lines)+'\n')
status=dict(status='ready_for_b',task_id=a.name,subdomain='T05_CSB',stack='compbio-gpu',gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['weighted proper rigid backbone superposition','nonlocal contact occupancy','shared representative selection under restraint reweighting','residue excursion and displacement covariance'],wrong_controls_failed=len(controls),strong_baseline_failed_regimes=nfail)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
