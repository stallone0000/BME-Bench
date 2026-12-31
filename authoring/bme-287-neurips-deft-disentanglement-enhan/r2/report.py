from verify import *
data=verify()
old=json.loads((here/'previous/A-STATUS.json').read_text())
def extreme(key):
    return max(data[n][key] for n in oracle)
def margins(name):
    m=data[name]['margin'].values()
    return [min(m),max(m)]
fresh=int((out/'fresh-seed.txt').read_text())
dev=7331951
status={k:old[k] for k in ('task_id','subdomain','stack','gpu_required','repo_url','commit_sha','platform')}
status.update(status='ready_for_b',round=2,
    real_system_mechanisms=['Posture-dependent drift of nuisance fields inside the cortical subspace',
    'Private equalizer changes, asynchronous motor responses and focal single-band events',
    'Changing cap bridges, pilot dropouts, gain drift and in-band artifacts',
    'Frozen four-layer Gaussian static/dynamic separation with subject-disjoint calibration'],
    wrong_controls_failed=5,strong_baseline_failed_regimes=len(data[controls[1]]['failed_regimes']),
    controls={k:{v:data[k][v] for v in ('reward','checks','failed_regimes','failed_sessions')} for k in controls},
    archive_winner_reward=load('archive')['reward'],
    oracle=dict(reward=data['oracle']['reward'],dev_seed=dev,validation_seed=fresh,validation_reward=data['validation']['reward'],
    full_runs=4,deterministic=True,dev_margin_pct=margins('oracle'),validation_margin_pct=margins('validation'),
    worst_prepare_sec=extreme('total_prepare_sec'),worst_wall_sec=extreme('wall_sec'),
    wall_headroom_x=600/extreme('wall_sec'),worst_combined_peak_rss_mib=extreme('combined_peak_rss_mib')),
    contract_sha256=hashlib.sha256((t/'environment/CONTRACT.md').read_bytes()).hexdigest(),
    evidence='results/r2',image_tag='bmebench-a-'+a.name+':r2')
r=f"""# Role A verification, Round 2

**Ready for independent Role B review.** The existing B and C reports refer to Round 1. The B report was read in full before editing. The previous task matched the archived task bytes. Earlier authoring material is preserved under r2/previous.

## Scope and source

The solver edits the observation stage for the same four-layer EEG Gaussian branch. The model, 11,656-byte frozen prefix, separately loaded decoder, MIT license and minimal shape and finiteness smoke check are unchanged. The pinned upstream extraction is checked by audit.py. PROVENANCE.md records the research context. The instrument and tolerances are synthetic research stressors. There are no diagnostic claims or new data dependencies.

In Round 1 the pilot and nominal maps constrained the geometry. Here the ocular and muscle fields have drifting projections onto the three cortical columns, with a shared latent posture change. The residual inside the cortical span survives a perfect spatial fit. A private equalizer transient also evades the pilot and can coincide with the physiological response. Independent single-band events can have the same timing. Contact faults, bridge changes, common reference pickup, interference bursts, shared session response and individual resting amplitudes remain. All 16 windows are available offline. The resource constraint is CPU time and combined peak RSS. There is no streaming claim.

Each run uses 12 cohorts with 96 calibration subjects and 512 disjoint query subjects per cohort, for 6,144 scored trials. The six errors are suppression, subject, temporal change, lateralization, reconstruction and quiet. Each has a maximum across the three cohort RMS values in each regime plus an independently pooled RMS over all selected scalars. All comparisons use unrounded values. A score below the ceiling by 100 × (1 − score / ceiling) percent has that much headroom.

## Reference and trade-offs

The reference profiles sensor gains against spectral residuals, estimates posture changes using multiband artifact statistics and accounts for uncertain source energy after projection. It separates private spectral shifts from session effects in calibration, then integrates over uncertain tilt intervals in query trials. The posterior couples rest and response with an activity-dependent covariance. The method consumes only public inputs. See architecture.md.

In results/r2/physics.log the first wet cohort shows the cost of shrinking observations 20% toward the prior. Quiet improves from 0.040939 to 0.033628 while suppression deteriorates from 0.092959 to 0.165256. In the first rapid cohort temporal smoothing improves quiet from 0.041342 to 0.039891 while change deteriorates from 0.055970 to 0.068372. Pooling 20% across hemispheres raises lateralization error from 0.074886 to 0.150247. With the removal gates disabled, reconstruction worsens from 0.043372 to 0.363157. Hooks confirm all four layers execute and both transition generators run 16 times. Independent numerical checks cover the physical invariants and all six score definitions.

## Mechanical discrimination

The Round 1 model was reconstructed from the surviving trajectory writes in VXheFAb. Step 47 and step 65 restore earlier backups. r2/recover.py reproduces the exact installed file in a-controls/r1_winner. The unmodified archive verifier awards 1.0 and all 30 scored cases equal the original Harbor results, including full-precision metrics. The Round 2 installer copies exactly that model. Its failures pass through the frozen decoder and all integrity and resource checks.

The strong control uses the full pilot, graph, iterative gain, reference, outlier, calibration and posterior machinery. It estimates both unknown projections by time-local multivariate ridge and tracks individual tilt with paired band contrasts and temporal medians. The decoupled control uses smooth reciprocal gains and nominal maps. In an initial run its decoded resting estimate crossed the hard bound by 0.0011. The final control clamps both clean estimates to the physiological support before deployment. The unconstrained evidence is in results/r2/uncapped-static. The standalone control uses the full working estimator and replaces the local decoder with direct inversion. All its submitted arrays match the oracle. Its only failure is the prefix check. The nop keeps the unmodified starter.

| Run | Reward | Checks | Cohorts over limit | Failed regimes | Prepare s | Wall s | Combined MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
"""
for k in oracle+controls:
    x=data[k]
    r+=f"| {k} | {x['reward']:.1f} | {x['checks']['pass']}/43 | {x['failed_sessions']}/12 | {len(x['failed_regimes'])}/4 | {x['total_prepare_sec']:.2f} | {x['wall_sec']} | {x['combined_peak_rss_mib']:.1f} |\n"
r+=f"""
## Score matrix

Each margin uses the error from its own run. R1 and strong are the two numerical controls. The other controls and exact unrounded results are in results/r2/verified.json.

| Scope and axis | Ceiling | Dev | Margin | Validation | Margin | R1 | Strong |
|---|---:|---:|---:|---:|---:|---:|---:|
"""
for group,values in limits.items():
    for name,cap in zip(names,values):
        k=group+'_'+name
        x,y=data['oracle'],data['validation']
        r+=f"| {group} {name} | {cap:.4f} | {x['scores'][k]:.6f} | {x['margin'][k]:.2f}% | {y['scores'][k]:.6f} | {y['margin'][k]:.2f}% | {data[controls[0]]['scores'][k]:.6f} | {data[controls[1]]['scores'][k]:.6f} |\n"
r+=f"""
## Freeze and reproducibility

Three preliminary holdouts passed the task and were promoted to development for margin calibration. In initial-lock, seed 1894178040 reached 13.35% on motion subject. The next revision changed the motion subject and quiet ceilings. In second-lock, seed 1024394470 reached 11.74% on motion suppression and 13.38% on motion reconstruction. The following revision adjusted motion suppression, lateralization and reconstruction. In third-lock, seed 128204459 gave 24.16% on rapid subject, so its ceiling was tightened from 0.0273 to 0.0270. All three sets of task hashes, limits and complete numerical results are retained. The solution and generator remained fixed across these revisions. The old scores in development folders correspond to earlier caps. See results/r2/lock.log for rescoring at the final limits.

The dev seed is {dev}. The final validation seed {fresh} was drawn after freezing the task bytes. The validation launcher overrides only the generator seed. Both suites were run twice in separate containers. Every cohort's float32 output digest and every sum of squared errors matched across repetitions. Each run also passed a fresh-worker replay of the last cohort with maximum difference zero. The full range across all 30 dev comparisons is {margins('oracle')[0]:.2f}% to {margins('oracle')[1]:.2f}%. Validation ranges from {margins('validation')[0]:.2f}% to {margins('validation')[1]:.2f}%. These measurements describe the recorded suites. A new independently authored generator or a new seed warrants its own audit.

The slowest final oracle verification took {extreme('wall_sec')} seconds against 600 seconds ({600/extreme('wall_sec'):.2f}×). Maximum total prepare time was {extreme('total_prepare_sec'):.2f} seconds against 240 seconds ({240/extreme('total_prepare_sec'):.2f}×). The largest individual request took {extreme('max_call_sec'):.2f} seconds. Combined peak RSS stayed at or below {extreme('combined_peak_rss_mib'):.1f} MiB of 3072 MiB. Docker used the requested linux/arm64 tag, two CPUs, all four thread caps, no networking, 4 GiB memory, automatic removal and an exit trap. See r2/README.md for replay instructions, results/r2/frozen.sha256 and controls.sha256 for the hashes, and PUBLIC-HANDOFF.md for the seven public files. The separately pinned license and upstream checks, syntax, task configuration and identity scan passed.
"""
(a/'A-REPORT.md').write_text(r)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
