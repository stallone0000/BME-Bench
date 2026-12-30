from stats import *
import json
s=json.loads(Path('seed_spec.json').read_text())
trials=['dev1','dev2','fresh1','fresh2','prior1']
controls=['nop','standalone_bypass','decoupled_or_static','strong']
for tag in trials:
    assert read(tag)[5]==1 and len(read(tag)[0])==12
    for i,(v,cap) in enumerate(zip(aggregate(tag),limits)):
        if i!=15: assert .15<=abs(1-v/cap)<=.24,(i,tag,v,cap)
for tag in controls:
    assert read(tag)[5]==0
for tag in ['dev','fresh']:
    assert read(tag+'1')[:3]==read(tag+'2')[:3]
strong=read('strong')[0]
failed=[i for i,r in enumerate(strong) if len(r[2])>=2]
assert len(failed)>=4 and all(len(strong[i][2])==5 for i in failed)
r='''# Role A validation · moving access phantom

## Scope and implementation

T09_BRB, physics-robotics. Stage 0 passed. The prefetched article and checkout are symlinks. The checked revision, section map and attribution are in PROVENANCE.md. No earlier B or C report existed. The only public material is inventoried in PUBLIC-HANDOFF.md.

This is a numerical bench problem about motion generation under uncertainty. It makes no claims about tissue tolerance or performance on patients. We scaled four circular sections to 35 mm each and used 10 disk locations per section with shared junctions. The two adjacent apertures move as a scan changes shortening and bend plane. Twelve deterministic families vary the amount and sign of roll, secondary bending, harmonics, response lag, gain spread and axial location of the constrictions. The obstacle counts and column ordering vary. Independent seeds resample orientation, phase, offsets, motion amplitude, sector placement, radii and clearance. A feasible shape history underlies the phantom, with perturbations to the desired tip pose. The worker receives reference poses, calibration, obstacles and boundary commands only.

The cleaned arm/cc_robot.py carries the original build_transform matrix and base-to-tip multiplication into batched NumPy. It handles zero curvature and removes duplicate junctions. The active arm/tdcr_robot.py retains the local tendon routing projection and adds through-section sums. The solver edits the calibrated response in that module and the trajectory method in arm/traj_optimizer.py. It uses the upstream transformation repeatedly for poses and derivatives and the tendon geometry for its motor cost. The accessible CPU path is deliberate. The image lacks the full JAX stack, and the reduced horizon makes GPU allocation unnecessary. There are no extra installations.

Each scan has 248 free command coordinates. The reference estimates passage positions from surface geometry and initial backbone projections. A coarse fit initializes joint refinement across 33 knots and three possible responses. This adapts the paper's exploration and refinement strategy to the moving phantom. The refinement couples the full tip frame, prefix cable speed, acceleration and jerk, bend limits and moving swept contact in damped normal equations. Pose linearization differentiates only each affected section before propagating through the chain. Relative closest approaches contribute gradients at both time endpoints. The planner uses chordal residuals internally. The independent grader uses the principal angle. A single tip fit cannot ensure shaft passage or smooth actuation. Initial approach selection matters because a shaft on the wrong side of a moving barrier can settle in a locally stable collision.

The reference assumes the obstacles can be separated into two bands by their initial longitudinal projections. This is a geometric initialization for this family of access phantoms. It has no general feasibility guarantee for unstructured clutter. The solver never sees the family index, generator, seed, latent path or scores during inference. No clinical measurements, throughput speedup or full general-purpose upstream package reproduction are claimed.

## Verification design

The root container runs tests/test.sh, initializes zero reward and launches the grader in isolated Python. Only arm Python sources are staged for a separate low-privilege numerical worker. The verifier checks the two required edits and fixed files, exercises response on the plan and a ramp, and checks the real model outputs. Independent replay in tests/physics.py uses rotation vectors and sinc translations, independent motor projections, signed closest approach over each shared interval and exact scoring on the command array. It does not import participant code. Every local and pooled limit is conjunctive. No score depends on timing. The worker has a 510 s timeout inside the 600 s Harbor allowance.

The contract audit covered base origin, rotation direction, scalar units, bend singularity, disk indexing, endpoint inclusion, delay padding, gain order, prefix routes, finite-difference support, moving sphere identities, self exclusions, simultaneous closest approach including stationary pairs, pose error branch, componentwise tolerances, aggregation, ties, and the offline information boundary. The sole public smoke has five straight knots and checks interfaces only. Private regression.txt checks straight and near-straight motion, a quarter circle, tendon sign, interior and stationary distance minima, calibrated ramps and three gradient comparisons.

## Oracle results

The Docker build used the sole tag bmebench-a-bme-140-iros-cr-solver-gpu-accelerated-kin:dev and the requested ARM64 base. The private verify script uses docker run --rm with networking off, two CPUs, a 2750 MiB container ceiling and no GPU. Run from this directory after building the task environment. Use ./verify oracle dev or ./verify oracle fresh. For controls replace oracle with the directory name under a-controls. The fresh variant changes only the seed in a disposable verifier copy. No Harbor agent trial was run.

Development used 74293. An initial replay at 68813457 left only 11.7% speed headroom. We reduced the internal speed and acceleration penalty onsets to 3.15 and 11.15 without changing any grading limits. Prior is the rerun of that suite. Fresh uses 179460247, first exercised after that change. Repeated pairs are bit-identical for the entire binary output. Time is test.sh duration and peak is cgroup memory. VRAM is zero.

| Run | Reward | Seconds | Peak MiB | SHA-256 of replay |
|---|---:|---:|---:|---|
'''
for tag in trials:
    _,_,digest,t,m,reward=read(tag)
    r+=f'| {tag} | {reward} | {t:.3f} | {m:.2f} | {digest} |\n'
tmax=max(read(tag)[3] for tag in trials)
r+=f'''
The slowest run took {tmax:.3f} s, giving {600/tmax:.1f}× timeout headroom. The current limits use threshold-relative headroom, 100 × (limit − value) / limit for maxima and the reversed difference for minima. Each local row reports the worst of twelve scans. Safety uses the minimum of world and self gaps. World contact sets that bound here. The self-only row is diagnostic and structurally nonbinding because near-neighbor pairs are excluded.

| Axis | Limit | Dev | Margin | Prior | Margin | Fresh | Margin |
|---|---:|---:|---:|---:|---:|---:|---:|
'''
r+=table(['dev1','prior1','fresh1'])
r+='''
 
All oracle suites passed 12/12 scans, 36/36 scenario histories, both required edits, all fixed-file checks, finite float64 shapes, both endpoints, all model consistency checks, five pooled limits and 60 local limits. These binary requirements have no percentage slack.

## Wrong controls

Each control ran through the same development verifier. The raw logs use zero-based scan indices. Local metric indices 0 through 4 denote P, R, V, A, J. Hard indices 0 through 7 denote command bend, realized bend, speed, acceleration, external and self clearance, peak position and peak orientation.

| Control | Reward | Seconds | Peak MiB | Pooled P, R, V, A, J | Failure |
|---|---:|---:|---:|---|---|
'''
for tag in controls:
    rows,pool,_,time,mem,reward=read(tag)
    title='strong_competent_baseline' if tag=='strong' else tag
    why='Required package unchanged' if not rows else f'{sum(bool(row[2] or row[3]) for row in rows)}/12 scans fail, {sum(bool(row[2]) for row in rows)}/12 exceed local metric limits'
    r+=f'| {title} | {reward} | {time:.3f} | {mem:.2f} | {", ".join(map(str,pool)) or "rejected before scoring"} | {why} |\n'
r+='''
* nop leaves both stubs intact. The separate executable in standalone_bypass uses independent rotation-vector kinematics and its own package. Its direct scan 00 probe produced a valid plan (bypass_probe.txt). The unchanged upstream package still fails the installation gate.
* decoupled_or_static solves each central-response pose with warm-started Levenberg–Marquardt, compensates the previous command and preserves boundaries. It passes pooled pose limits but collides on all twelve scans.
* strong_competent_baseline uses nine deterministic complete trajectory starts including rolling modes in the linearized terminal nullspace. It shares the calibrated numerical derivatives and full joint refinement machinery, scouts all nine and refines three through increasing penalties. Selection explicitly ranks actual hard and local violations including self-distance, principal-angle error, and all five metric costs. Its failure is numerical, with a successful interface, finite replay and five valid scans. Six scans exceed all five local axes individually. Scan 07 passes those five limits but violates swept clearance, for seven failed regimes in total. No control was cut off for time or memory.

| Strong scan | P4 | R4 | V RMS | A RMS | J RMS | Minimum external gap | Result |
|---|---:|---:|---:|---:|---:|---:|---|
'''
for i,(metrics,hard,local,violations) in enumerate(strong):
    r+=f'| {i:02} | '+ ' | '.join(map(str,metrics+[hard[4]]))+' | '+('Fail' if local or violations else 'Pass')+' |\n'
r+='''
The controls establish discrimination against these implementations only. The benchmark has not been tested against the named frontier model. Public hashes, source audit and syntax checks are reproducible via audit.py. The root-level final logs supersede the archived first-pass logs.
'''
Path('A-REPORT.md').write_text(r)
status=dict(status='ready_for_b',task_id=s['task_id'],subdomain=s['subdomain'],stack=s['stack'],gpu_required=False,repo_url=s['repo_url'],commit_sha=s['head_sha'],real_system_mechanisms=['chained circular-arc forward kinematics','three-response calibrated tendon-driven tracking','prefix tendon velocity, acceleration and jerk','moving swept-sphere and self-clearance constraints','joint full-horizon pose refinement'],wrong_controls_failed=4,strong_baseline_failed_regimes=sum(bool(row[2] or row[3]) for row in strong),strong_baseline_multi_axis_failures=len(failed))
Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
