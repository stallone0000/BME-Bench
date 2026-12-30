from verify_round import *
audit=read('audit')
dev=audit['oracle']
val=audit['oracle_val']
oracles=[v for k,v in audit.items() if k.startswith('oracle')]
worst=max(r['seconds'] for r in oracles)
peak=max(r['worker_peak'] for r in oracles)
margins=[m for v in (dev,val) for m in v['headroom']]
report=f"""# Role A verification, Round 1

Ready for independent verification on linux/arm64. The archived winner reproduced all 48 Round 0 scores and earned 1.0 there. With the same two source files it earns 0.0 on Round 1. All five negative controls earned 0.0. The two development runs and two independent-seed runs each passed 12/12 at reward 1.0.

## What changed

The single compression decision now covers four full-bank training checkpoints on the real recurrent encoder, autoregressive decoder and conditional domain classifier. The reference takes three pairs of Adam steps in order, updating the critic first and then differentiating through both inputs to the updated critic in the joint mortality and reconstruction step. It preserves the two optimizer histories. Source emphasis rotates by neighbor rank. Only the original one-event and three-survivor support per condition can be reused. Each epoch separately conserves each outcome fraction and obeys the box. Momentum error and accumulated update error both carry over. An error corrected later still counts at the earlier epoch.

The teacher is the full bank throughout. Scoring measures a replay approximation along that path. It does not simulate an independently trained student, impose an online information embargo or estimate clinical efficacy. This is a new storage-constrained engineering task. See PROVENANCE.md for upstream mapping and license notes. Intact model, sampler, utility and license files match the pinned checkout. The private generator supplies synthetic vectors and stays directly. It uses neither fitted patient weights nor actual hospital records.

The development generator uses admissions seed 730901 + 101i and model seed 54321 + 73i. Both formulas get the fresh offset {cfg['seed_offset']} in validation. The twelve cases span early and late disturbances in perfusion, desaturation, renal change, fever, sensor drift and monitor gaps. Each has 16 sources of 40–48 stays. The smoke exercises the small two-source interface only. The case ceiling applies independently to every disturbance, including both variants of each family.

## Mechanical checks

The shell checks the twelve locked digests. The worker resolves the private bank by absolute sibling path in isolated Python. It checks direct bases, method interfaces, source order, response arrays, state, support persistence, boxes and stratum sums. It computes all reference checkpoints independently of the candidate, passing the candidate separate tensors. Candidate and grader share an interpreter. Ordinary mistakes and bypasses are checked, with no security sandbox claim. Process-group RSS sampling can miss brief peaks.

The solution models the full reference schedule with copied networks, normalizes response rows within strata and factors the temporal objective. It ranks common support changes with four separate ridge projections, then screens simultaneous four-column changes in the full temporal metric. It solves bounded survivor allocations on each promising support and balances the four losses through a simplex dual. It stops early on a sufficiently good feasible design. No case identifiers, private data, constants for individual cohorts or test files enter the solution.

The original 24-prefix audit and the accelerated reference agreed exactly on 4 cases × 4 checkpoints × 4 blocks. The independently implemented solution path differed by at most 2.23e−16. A separate filter calculation agreed to 2.23e−16. Negative entries, support churn, box violations and changed outcome mass were each rejected. See runs/r1/final-crosschecks.log.

## Numerical gates

Headroom is 100 × (1 − observed / ceiling). The individual row uses the maximum of the 12 independently bounded case values. All eight limits on both suites are inside the requested band. The oracle used at most {worst:.3f} s for the full verifier, giving {565/worst:.2f}× against the 565 s worker cutoff and {600/worst:.2f}× against the overall 600 s budget. Highest sampled oracle RSS was {peak/2**20:.2f} MiB.

| Measure | Ceiling | Development | Margin | Fresh | Margin |
|---|---:|---:|---:|---:|---:|
"""
for j,lock in enumerate(['pool','single']):
    for i,n in enumerate(names):
        k=4*j+i
        report+=f"| {n} {['RMS','max'][j]} | {cfg['limits'][lock][i]} | {dev[lock][i]:.8f} | {dev['headroom'][k]:.2f}% | {val[lock][i]:.8f} | {val['headroom'][k]:.2f}% |\n"
report+="""
## Gate results

| Run | Reward | Cases passed | Seconds | Sampled peak MiB | Failed families |
|---|---:|---:|---:|---:|---:|
"""
for k,r in audit.items():
    families=len(r['failed_families']) if 'failed_families' in r else 'interface'
    report+=f"| {k} | {r['reward']} | {r['counts']['pass']}/12 | {r['seconds']:.3f} | {r['worker_peak']/2**20:.1f} | {families} |\n"
report+="""
| Numerical control | Forecast RMS | Mortality RMS | Calibration RMS | Domain RMS | Violations by axis in order |
|---|---:|---:|---:|---:|---|
"""
for k,r in audit.items():
    if r['reward']==0 and 'pool' in r:
        report+='| '+k+' | '+' | '.join(f'{x:.7f}' for x in r['pool'])+' | '+', '.join(map(str,r['failures_per_axis']))+' |\n'
report+="""
* The unchanged winner accepts the tuple-compatible bank. Its constant plan is legal and goes through every numerical check. The failure is measured loss of fidelity. Source hashes and recovery steps are in a-controls/r0_winner. The archived and reconstructed result files are equal after removing peak RSS.
* The competent control uses the same teacher, four responses, temporal metric, constrained refit and final minimax solver. It runs twelve deterministic starts, alternating exact fixed-weight within-stratum exchanges and joint bounded weight updates for up to ten sweeps. It polishes the best four supports. It cannot anticipate how moving a stay changes the available continuous weight directions during the exchange.
* The decoupled control uses the full teacher and shared-support search but minimizes the four instantaneous errors independently of their history by using a diagonal temporal metric.
* The standalone pair passes its own smoke, leaving the required entry points unimplemented. The no-op leaves the starter unchanged. Both fail at the required interface.

## Calibration history and reproduction

The first pilot passed with excessive margins. A second pilot exposed a difficult renal cohort and failed an individual limit. Both became calibration data. The revised search evaluates more projected exchanges, changes the relative block scales and refits all temporal weights on each proposed support. The independent validation bank was generated with a fresh random offset after that revision. All 12 cases passed twice at the initial freeze.

Two secondary checks on the retired calibration sets then exposed a maximum margin of 29.56%. The oracle search stopping threshold changed from 0.094 to 0.092 to permit more work on borderline cases. Using only the two retired sets, cap.py capped each original ceiling at the smaller diagnostic result divided by 0.721, rounded down to four decimal places. This tightened all four pooled ceilings and the forecast and calibration individual ceilings. The formula and its inputs are preserved under cap.py and calibration/r1/first-cap. These checks did not change any seed or select the validation cases. The network, generator and objective are unchanged. The final runs reuse the original independent validation draw. check_calibration.py verifies the cap derivation and exact equality of the development and validation outputs before and after this adjustment. The 96 errors remain identical. Pre-adjustment results are in calibration/r1/pre-cap. The two retired sets also pass under the final limits. They are diagnostic checks outside the development and validation gates. Their margins span 14.42% to 27.90%. The minimum is on the retired renal case. The 15–24% band applies to the full development and independent validation gates. Detailed diagnostics are in runs/r1/calibration.json. The validation generator differs only in SEED_OFFSET. Results apply to the tested seeds, with no claim about other draws or solver attempts.

The complete task digests and validation file digest are in runs/r1/freeze.json. The two oracle runs on each suite agree exactly after removing peak RSS. runs/r1/audit.json is computed by verify_round.py from actual gate results. The test and solution are offline. Docker uses the required ARM64 neuro-signal image with two CPUs, 3 GiB memory and swap limit, no GPU, no network, ephemeral containers and read-only input mounts. The verifier runs through test.sh. No new Harbor solver job was used.

From the benchmark root, use the saved validation directory and these commands. Generating another seed would change the experiment.

```bash
id=bme-127-npjdigitalme-bridging-data-gaps-of
a=authoring/$id
docker build -t bmebench-a-$id:r1 tasks/$id/environment
bash "$a/gate.sh" oracle oracle_repeat oracle_val oracle_val_repeat
bash "$a/gate.sh" r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop
python3 -B "$a/verify_round.py"
bash "$a/regression.sh"
python3 -B "$a/check_calibration.py"
docker rmi -f bmebench-a-$id:r1 || true
```
"""
(a/'A-REPORT.md').write_text(report)
old=json.loads((a/'round0-a/A-STATUS.json').read_text())
old.update(status='ready_for_b',round=1,wrong_controls_failed=5,
    real_system_mechanisms=['four-checkpoint alternating critic and recurrent adaptation',
    'irreversible shared admission support with per-epoch event conservation',
    'time-coupled replay momentum and accumulated update error',
    'four dual-locked response histories'],
    strong_baseline_failed_regimes=len(audit['strong_competent_baseline']['failed_families']),
    validation_seed_offset=cfg['seed_offset'],oracle_passes=4,oracle_reward=1.0,
    oracle_seconds_max=worst,runtime_headroom=600/worst,worker_headroom=565/worst,
    metric_headroom_percent=[min(margins),max(margins)],controls={k:r['reward'] for k,r in audit.items() if not k.startswith('oracle')},
    evidence='runs/r1/audit.json')
(a/'A-STATUS.json').write_text(json.dumps(old,indent=2)+'\n')
