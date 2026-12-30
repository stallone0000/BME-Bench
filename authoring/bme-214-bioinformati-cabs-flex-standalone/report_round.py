"""Generate Role A evidence after repeatability, replay and discrimination checks."""
from check_round import *

s=check()
seed=int((folder/'fresh-seed.txt').read_text())
runtime=600/max(s[key]['seconds'] for key in oracles)
lo=min(s[key]['headroom_pct'][0] for key in oracles)
hi=max(s[key]['headroom_pct'][1] for key in oracles)
axes=list(limits[-1])
fmt=lambda row:' | '.join(f'{row[k]:.7f}' for k in axes)
def emit(text=''):
    report.append(text)
report=[]
emit(f"""# Role A verification, Round 2

**Ready for independent Role B review.** All four oracle runs passed 59/59 checks. Across 25 continuous limits per suite, measured headroom was {lo:.3f}% to {hi:.3f}% using 100 × (1 − score/limit). The slowest oracle had {runtime:.2f}× time headroom. Resource and consistency checks are binary gates. No numerical errors are clipped for scoring.

## Replaying the previous winner

The archived trial is `{trial.relative_to(root)}`. The three exact edit commands are preserved in `a-controls/r1_winner/` along with both resulting modules. `check_round.py` verifies those commands against the original trajectory and rebuilds the modules from the archived starter without the trailing smoke commands. Both modules agree byte for byte. Docker replay against the archived suite passed 83/83 with reward 1.0 and reproduced every reported metric from the solver trial. The same two modules pass the new smoke test and all structural and interface checks. In the new graded assay the winner receives 0.0 on quantitative error.

The solver used derivatives of fixed-conformation serial depletion to select a shared panel, then fit positive weights across the entire nonlinear untreated protocol. Its two-argument fractions call remains available. The driver evaluates its actual panel through the same tagged assay as every other submission. No task-specific adapter, source recognition or alternate scoring is involved.

## Physical changes and grounding

The upstream weighted alignment, strict nonlocal contacts, medoid frame extraction and trajectory analysis stay in the execution path. `PROVENANCE.md` lists the checkout, extraction lines and CA sources. The audit verified five coordinate traces against the original atom records. A private generator deforms those structures with collective modes and local bond correction. Four regimes stress core protection, overlapping basins, inventory skew and mobile termini over eight segment and restraint configurations. Each regime contains 128 trajectories.

An irreversible pulse transfers free molecules into a channel with modified affinity. A single mass balance fixes the activity for competing channels. The collected fraction is permanently removed. Between captures, a reversible transition over contact patterns redistributes survivors while preserving the tag. The archive induces its own transition matrix through its observed frames and initial populations. Both conditional structures are scored at every collection and after the final dwell. The five axes measure position, mean excursion, central covariance, contact map and joint log activity and tagged yield. This controlled assay extends the upstream analysis and makes no claims of measured dynamics.

The oracle propagates sensitivities through pulse transfer, implicit activity, depletion, transition probabilities and conditional normalization. It builds a local quadratic form from all five responses, preserves replica masses in constrained elimination and exchange, and refines panel populations on the full protocol. The fixed frame budget and positive, metered inventories apply at once to the two channels. No hidden seed, geometry table or test identifier is read by the solution.

## Validation design

The verifier stages the five contract modules, checks fixed bytes and prefixes, traces upstream calls and reconstructs the archive independently. Its reference uses pairwise city-block distances on the binary maps and an explicit stochastic matrix. Direct profile, boundary, immutability and repeated-call checks are separate from the 512 scored trajectories. The only smoke fixture in the image is a six-frame interface check.

The first holdout (966773198) passed but had two margins outside the requested range, 24.118% for position and 14.948% for contact. It became calibration data. Its complete logs are under `calibration-r2/`. The regime limits changed from 0.0542 to 0.05385 and from 0.1358 to 0.1369 respectively. Pooled limits, model, oracle and generator remained fixed. The final 22 files were hashed before drawing seed {seed}. The new suite differs only in the seed. The development seed is 2843571. `results-r2/frozen.sha256` and `results-r2/checks.json` give the file and output digests. Duplicate runs compare the concatenated raw output bytes for all scored cases via SHA-256 in addition to comparing all numerical metrics.

| Run | Reward | Checks passed | Seconds | Peak RSS MiB | Time ratio |
| --- | ---: | ---: | ---: | ---: | ---: |""")
for name in oracles+controls:
    r=s[name]
    emit(f"| {name} | {r['reward']} | {r['counts']['pass']}/59 | {r['seconds']:.3f} | {r['rss']} | {600/r['seconds']:.2f}× |")
emit("""
## Scores and headroom

| Scope | Position | Excursion | Covariance | Contact | Process |
| --- | ---: | ---: | ---: | ---: | ---: |""")
for key,limit in [('Pooled ceiling',limits[-1]),('Each regime ceiling',limits[0])]:
    emit(f'| {key} | {fmt(limit)} |')
for key in ('dev','fresh'):
    for name,row,mar in zip(('core','overlap','skew','termini','pooled'),metrics(key),margins(key)):
        data=' | '.join(f'{row[k]:.7f} ({mar[k]:.2f}%)' for k in axes)
        emit(f'| {key} {name} | {data} |')
emit("""
## Controls

The score table below includes only controls with fully reconstructed panels. The count gives regimes with at least one exceeded ceiling. All controls ran against the development suite.

| Control | Position | Excursion | Covariance | Contact | Process | Failed regimes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |""")
for key in controls:
    if 'failed_regimes' in s[key]:
        emit(f"| {key} | {fmt(metrics(key)[-1])} | {len(s[key]['failed_regimes'])}/4 |")
emit("""
* The competent baseline uses all five channel-aware derivatives, three starts, replica-constrained forward admission with refitting, within-replica swaps and nonlinear refinement. It passes every interface and reconstruction check.
* The static control keeps the pulse, competing capture, two passes and panel optimization but assumes no conformational relaxation when selecting the archive.
* The tangent-only control uses the complete joint model including exchange, retaining the solution of the local quadratic problem without nonlinear refitting.
* The standalone implementation installs the working solution in a separate package and passes its own smoke test. The staged submission still lacks the requested methods. The no-op leaves the original starter untouched.

## Audit and reproduction

The private `physics` runner checks absolute mass, irreversible tag accounting, detailed balance and agreement with finite differences on 15 additional cases. The largest absolute mass discrepancy was below 1e−12, and all three derivative discrepancies were below 1e−8. See `results-r2/physics.log`.

The image was built only from environment/ with the requested Round 2 tag on ARM64. Each manual run used automatic removal, two CPUs, the four thread variables set to two, disabled networking and a 4 GiB container memory limit. The internal test script sets numerical libraries to one thread as disclosed. The runner traps termination and stops only its own named container. Each run has a log, results.json and reward.txt under `results-r2/`. The role handoff excludes all private code, trials, validation data and reports.

For reproduction build the image with the same tag, run `./verify replay`, `./physics`, then `./verify NAME` for each run in the timing table. Run `python3 audit.py` and `python3 -B check_round.py`. The historical B and C reports apply to Round 1. Round 2 awaits independent verification.""")
(a/'A-REPORT.md').write_text('\n'.join(report)+'\n')
status=read(a/'r1/A-STATUS.json')
status={k:status[k] for k in ('task_id','subdomain','stack','gpu_required','repo_url','commit_sha')}
status.update(status='ready_for_b',round=2,dev_seed=2843571,fresh_seed=seed,
    real_system_mechanisms=['weighted backbone alignment, contact maps and observed representatives',
      'metered replica inventory, irreversible labeling and competing capture',
      'reversible contact-dependent exchange of survivors and conditional profiles'],
    oracle_runs=len(oracles),oracle_rewards={k:s[k]['reward'] for k in oracles},
    wrong_controls_failed=len(controls),control_rewards={k:s[k]['reward'] for k in controls},
    r1_replay_reward=1.0,r1_quantitative_exact_match=True,
    strong_baseline_failed_regimes=len(s['strong_competent_baseline']['failed_regimes']),
    binding_headroom_pct=[lo,hi],runtime_headroom=runtime,proof='results-r2/checks.json')
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
