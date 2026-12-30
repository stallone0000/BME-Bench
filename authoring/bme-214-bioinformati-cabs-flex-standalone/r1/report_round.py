from check_round import a, result, oracles, controls, check, read, folder
import json

stats=check()
seed=int((folder/'fresh-seed.txt').read_text())
dev,fresh=[result(x)['quantitative'] for x in ('dev','fresh')]
slow=max(stats[k]['seconds'] for k in oracles)
peak=max(stats[k]['rss'] for k in oracles)
all_m=[v for k in oracles for v in stats[k]['binding_pct']]
ind=[v for k in oracles for v in stats[k]['individual_pct']]
strong=len(stats['strong_competent_baseline']['failed_regimes'])
lines=[]
add=lines.append
add(f'''# Role A · Round 1

**Ready for independent Role B verification.** The original winning files earned 1.0 on the archived suite and 0.0 on the new suite. The reference passed all 1,116 checks on each of three runs per seed. The strong control met inventory and profile requirements and exceeded quantitative limits in {strong} of eight regimes.

## Task and upstream boundary

The task remains a single CPU analysis path on the ARM64 compbio-gpu base. The pinned checkout and line-level mapping are in PROVENANCE.md. I read the previous B report before editing. Its static multi-condition scores left the winning solver over 30% pooled slack on every axis. Both editable signatures and their fixed prefixes are unchanged. Weighted proper superposition, strict nonlocal contacts, observed representative extraction and mean Euclidean excursion retain their upstream semantics.

The engineering extension couples an ensemble archive to an ordered equilibrium separation. Every replica contributes its original total mass to the starting pool. Each prescribed recovery fixes a log activity through the saturating bound fraction. Captured conformers leave the mixture. The second pass inherits the first pass residue. One panel must reproduce the profiles of every cut, the final residue and the entire activity history. All rows are available offline. Frame order has no physical time interpretation.

Each suite has eight preparation regimes and 64 trajectories per regime, stratified across eight backbone segments from five original structures. Coordinate triplets were checked directly against the pinned CA records. Perturbations use elastic graph modes, heterogeneous flexibility, replica displacement, local bond projections, proper rigid transforms and one-sided distance-restraint energies. Regimes change mode count, localization, population tilt, restraint strength and replica separation. They share the scaffold bank to avoid confounding difficulty with chain length. These are simulated deformations and a benchmark-defined separation model. There are no experimental activity labels or claims of measured kinetics.

## Reference and grader

The reference implicitly differentiates each recovery equation through the remaining feed. It combines all fraction sensitivities, including the moving excursion center, covariance and contact terms, in a local quadratic approximation. A bordered linear system imposes the replica equalities during support reduction. The search uses inverse downdates, swap pricing with relaxed populations and deterministic block perturbations. A projected Gauss–Newton refinement evaluates the full nonlinear trajectory. This is an approximate optimization method.

The private physics check uses 15 additional cases with two to six affinity rows. The maximum absolute recovery balance residual was 2.23e−16 or less. The mass-weighted sum of all cuts and residue reconstructed each initial population within 5.56e−17. Directional finite differences agreed with the analytic propagation derivatives within 8.83e−10. The physics script and results-r1/physics.log retain the check.

The driver solves for activities on normalized feed. The verifier independently tracks absolute mass and bisects in log activity, recomputes the aligned input and contacts, then reconstructs every archive summary. It records source inventory separately so a nonconserving answer still receives quantitative diagnostics. Tests include byte and prefix hashes, code snapshots, analytical profiles, boundary cases, repeated calls in reverse order, input checks and peak verifier RSS. Candidate code and scoring share one Python process. The integrity checks cover the documented edit boundary and are not a hostile-code sandbox.

## Frozen calibration

Development seed 380119 and unseen seed {seed} differ only in the master draw. The public contract, solution and tests were hashed before drawing the latter. All score and regime dictionaries are identical on reruns of the same seed. Headroom is 100 × (1 − error / limit). The pooled and worst metrics span {min(all_m):.2f}% to {max(all_m):.2f}%. Across all 80 individual regime comparisons the range is {min(ind):.2f}% to {max(ind):.2f}%. The slowest of six verifier runs took {slow:.3f} s for {600/slow:.2f}× headroom against 600 s. Peak verifier RSS was {peak:.2f} MiB.

| Axis | Scope | Limit | Dev error | Dev margin | Fresh error | Fresh margin |
|---|---|---:|---:|---:|---:|---:|''')
for axis in dev['pooled']:
    for scope in ('pooled','worst'):
        lim=dev['limits_'+scope][axis]
        cells=' | '.join(f"{x[scope][axis]:.7f} | {x['headroom_pct'][scope][axis]:.2f}%" for x in [dev,fresh])
        add(f"| {axis} | {scope} | {lim:.4f} | {cells} |")
add('''
## Docker discrimination

The score columns are pooled errors. Fresh runs use the post-freeze seed. All other rows use the development seed. Counts include all interface and integrity probes. A missing score means the staged methods did not produce an archive.

| Run | Reward | Pass / total | Regimes over ceiling | Position | Excursion | Covariance | Contact | Activity | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|''')
for key in oracles+controls:
    row=stats[key]
    q=result(key)['quantitative']
    failed=len(row.get('failed_regimes',{})) if 'pooled' in q else '—'
    vals=' | '.join(f"{q['pooled'][ax]:.6f}" if 'pooled' in q else '—' for ax in dev['pooled'])
    add(f"| {key} | {row['reward']} | {row['counts']['pass']} / {row['counts']['total']} | {failed} | {vals} | {row['seconds']:.3f} |")
add(f'''
* **r0_winner** contains the original four edits and reconstructed modules. The complete Round 0 quantitative object matches the archived Harbor trial exactly, with 377/377 checks. On Round 1 all five pooled errors independently exceed their limits. {stats['r0_winner']['inventory_fails']} inventory checks also fail. The methods still execute and pass the structural profile checks.
* **strong_competent_baseline** uses all stages, the same implicit response model and nonlinear refinement, three forward support starts, fully refitted conditional insertion gains and within-replica mass transfers. It fails pooled position and activity, with activity over the ceiling in every regime.
* **decoupled_or_static** uses the reference search with fresh aliquots at each recovery. **first_cycle** propagates depletion for the first pass only. Both still return valid inventories and run the unmodified two-pass driver.
* **standalone_bypass** installs the working reference in a separate package and passes its own smoke test. The staged starter remains unimplemented. **nop** leaves the starter untouched.

## Reproduction and audit trail

The build uses only environment/ and the tag bmebench-a-{a.name}:r1. From this directory run the private verify helper with one label from the table or replay for the archived check, after building that image. It sets two CPU cores and all four requested thread variables to 2. The suite sets the documented single thread internally. Containers use automatic removal, an internal timeout, a stop trap, a 4 GiB container limit and disabled networking. The verifier checks its own 3 GiB RSS limit.

Results are in results-r1/<label>/results.json, reward.txt and run.log. checks.json summarizes the release assertions in check_round.py. frozen.sha256 pins the 21 task files. The private fresh/ tree uses the post-freeze seed. The audit script checks anonymity, public hashes, prefix digests, solution syntax, contract thresholds, Harbor configuration and trace correspondence. Only PUBLIC-HANDOFF.md and the public task files are intended for blind review.

Earlier exploratory results in the pilot directories informed calibration and are excluded from the release checks. A preflight indexing error was corrected before freeze. Editing the private replay wrapper during initial runs caused shell errors after the verifier had written its results. The final wrapper was syntax checked, interrupted queues were restarted and both suites were confirmed in clean runs. Prior B and C reports pertain to Round 0.
''')
(a/'A-REPORT.md').write_text('\n'.join(lines))
status=read(a/'r0/A-STATUS.json')
status.update(status='ready_for_b',round=1,real_system_mechanisms=[
'weighted proper backbone alignment and strict nonlocal contact maps',
'observed representative archive with per-replica mass conservation',
'two-pass equilibrium capture with irreversible depletion and mixture-dependent activity',
'collection and residue excursions, displacement correlations and occupancy'],
wrong_controls_failed=len(controls),strong_baseline_failed_regimes=strong,dev_seed=380119,fresh_seed=seed,oracle_runs=len(oracles),
oracle_rewards={k:stats[k]['reward'] for k in oracles},control_rewards={k:stats[k]['reward'] for k in controls},
r0_replay_reward=1.0,r0_quantitative_exact_match=True,binding_headroom_pct=[min(all_m),max(all_m)],runtime_headroom=600/slow,
proof='results-r1/checks.json')
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
