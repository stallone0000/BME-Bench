from pathlib import Path
import json, re
a=Path(__file__).resolve().parent
seed=json.loads((a/'seed_spec.json').read_text())
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
names=controls+['oracle1','oracle2']
logs={n:(a/(n+'.log')).read_text().splitlines() for n in names}
assert logs['oracle1'][:-3]==logs['oracle2'][:-3]
assert all(logs[x][-1]=='reward 0.0' for x in controls)
assert all(logs[x][-1]=='reward 1.0' for x in names[-2:])
assert all('contact balance' in logs[x][-4] for x in controls[:3])
assert 'identical' in (a/'verify-fixtures.log').read_text()
def info(n,k):
    return float(logs[n][k].split()[-1])
def scores(n,i):
    return [float(x) for x in logs[n][i].split()[1:7]]
oracle='oracle1'
strong=controls[-1]
violations=[row.split()[-1] for row in logs[strong][1:13]]
multiple=[i for i,x in enumerate(violations) if ',' in x]
assert len(multiple)>=4
anyfail=sum(x!='pass' for x in violations)
limits=[[.01405,.00205,.000955,.00121,.00271,.00720],[.0256,.00575,.00270,.00378,.00685,.01375]]
axes=['Tissue','Interface','Linear impulse','Moment of impulse','Marker velocity','Deformation']
lines=['''# Round 0 engineering report

## Scope and evidence

This task calibrates and replays a synthetic, embedded needle and driven thread span in a heterogeneous, relaxing tissue block. All measured performance below is from local ARM64 Docker runs. No frontier-model trial was conducted. The reference paper describes qualitative suturing, not the inverse experiment or clinical tolerances. The engine extension is a benchmark model of embedded drag with tracked instrument poses and effective inertia. It does not simulate tissue fracture, full flexible thread dynamics or patient outcomes.

The supplied paper and pinned source were read locally. PROVENANCE.md maps the operators. A trimmed CPU path is appropriate for deterministic 16³ grids with 576–720 material points and 24 markers. The engine uses the supplied quadratic weights, fused stress and momentum scatter, velocity and affine gather, deformation updates, elastic stress, arc and polyline distance queries and rigid impulse and torque accumulation. The original host math was corrected for column ordering and the gather for physical grid spacing. The private affine test checks an arbitrary nonsymmetric linear field. Recorded maximum error is 4.48e-8 or less. There are no scene, rendering, Unity, asset, CUDA or network requirements.

The three editable files implement stress history, simultaneous two-body contact and identification. The reference eliminates nodal velocities, solves the remaining 12 rigid degrees of freedom and returns individual impulses, including overlapping contacts. The verifier recovers final twists independently by conservation and checks the local contact law. Finite differences through the full 3-D trajectories feed a damped nonlinear fit. It aligns the two clocks separately and projects common marker translations and channel drifts out of the weighted residuals and sensitivities. Whole-vector robust weights vary during refinement. There are at most 99 full calibration rollouts per reference fit.

The first sensor pilot gave weak discrimination. The final generation models load-dependent sensor gain loss, pickup, background lock and registration jitter along with missing intervals. All final data were regenerated after the affine regression fix. Every specimen has its own crossed excitation, stiffness contrasts, radii, fractional relaxation and axial resistance. A second drive changes geometry, waveform and amplitude. The estimator sees only calibration. Fixed clean targets come from the same discretization as the benchmark, with no external experimental ground truth. The observer and independent affine test constrain consistency. Regeneration with verify-fixtures.sh is byte-identical.

## Execution

Run gate.sh for the entire build and gate. It uses the assigned local base, Docker build without network and fresh removed containers with two CPUs, no network, no GPU and a 2800 MiB memory and swap limit. Timing covers test.sh including the fresh static C++ build. Peak values come from cgroup memory.peak and include setup. Container root is retained. Only the compiled measurement subprocess is isolated in an empty filesystem with a nonprivileged identity. Digests cover the fixed host and the grader rebuilds it with the submitted three sources. A nominal replay exercises the forward path separately. A one-point interface smoke passed both before and after installation.

Image '''+(a/'image.log').read_text().strip()+'''

| Run | Reward | Verifier seconds | Peak MiB | Outcome |
|---|---:|---:|---:|---|''']
explain=['Unchanged host fails contact balance','Separate predictor fits a record successfully, unmodified host fails contact balance','Both tools treated as kinematic, fails finite-inertia balance','All six pooled limits exceeded','All checks passed','Identical score lines']
for n,msg in zip(names,explain):
    lines.append(f'| {n} | {info(n,-1):.1f} | {info(n,-3)/1e9:.3f} | {info(n,-2)/2**20:.2f} | {msg} |')
slow=max(info(n,-3)/1e9 for n in names[-2:])
assert slow<120 and max(info(n,-2) for n in names)<3*2**30
lines.append(f'''
The 600 second verifier allows {600/slow:.2f} times the slower clean run. The 120 second engineering target allows {120/slow:.2f} times that run. GPU allocation and VRAM were zero. The build and run logs are adjacent. The standalone control places its fully built calibration predictor outside the collected paths. The kinematic control solves the overlapping nodal response under prescribed twists. The strong control uses the exact same full contact and stress solvers, alignment search, finite differences, drift and common-motion regression and damped box-constrained fit. It uses conventional componentwise Huber reweighting with an annealed threshold ending at 1.345 nominal standard deviations. It passes physical validation and fails on accuracy.

## Calibration

Each error is lower-is-better. Headroom is 100 × (limit − measured) / limit. The equivalent excess of the limits over the measured scores also falls within 15–24%. Worst means the maximum across the twelve separately checked cases. Both gates bind for every axis.

| Axis | Gate | Reference | Limit | Headroom | Strong |
|---|---|---:|---:|---:|---:|''')
for i,axis in enumerate(axes):
    for j,g in enumerate(['mean','worst']):
        v=scores(oracle,13+j)[i]
        b=scores(strong,13+j)[i]
        l=limits[j][i]
        h=100*(1-v/l)
        assert 15<=h<=24 and 1.15<=l/v<=1.24 and b>l
        lines.append(f'| {axis} | {g} | {v:.10g} | {l} | {h:.2f}% | {b:.10g} |')
lines.append(f'''
Discrete checks pass in both reference runs. Each supplies ten finite in-box parameters and complete traces, with 12/12 nominal probe matches, 12/12 safe replay trajectories, zero out-of-grid particles, zero nonfinite outputs and zero balance violations. These are exact pass requirements with no permitted violation count. Numerical tolerances and safety intervals are specified in CONTRACT.md and are separate from the six quality axes.

The strong baseline violates at least one individual ceiling in {anyfail}/12 regimes and at least two in {len(multiple)}/12. IDs use zero-based data filenames. Tissue and deformation fail together in 0, 6, 9 and 11. All reference rows pass. For numeric rows see oracle1.log, oracle2.log and strong_competent_baseline.log.

| ID | Points | h (mm) | Relaxation (ms) | Needle / span mass (mg) | Strong violations |
|---:|---:|---:|---:|---|---|''')
for i,row in enumerate((a/'data-audit.log').read_text().splitlines()[:12]):
    p=row.split()
    masses=row.split('masses [')[1].split(']')[0].split()
    lines.append(f'| {i} | {p[2]} | {p[6]} | {p[8]} | {int(float(masses[0]))} / {int(float(masses[1]))} | {violations[i].replace(",",", ")} |')
lines.append('''
## Handoff

PUBLIC-HANDOFF.md enumerates the public digest set, private-files.sha256 the remaining task files. Preserve UPSTREAM-LICENSE with the complete source distribution. The named notice stays outside the internal blinded evaluation view. No claims about external distribution clearance or model success rates are made.
''')
(a/'A-REPORT.md').write_text('\n'.join(lines))
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['3-D affine particle-grid transfers with finite-strain stress history','embedded needle and strand geometry with simultaneous two-way impulse and torque coupling','multi-sensor inverse calibration and held-out deformation replay'],wrong_controls_failed=4,strong_baseline_failed_regimes=len(multiple),strong_baseline_any_failure_regimes=anyfail)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
