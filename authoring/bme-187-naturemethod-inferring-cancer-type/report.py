"""Render private engineering notes from the checked, frozen run matrix."""
import json
from pathlib import Path
from check import results,here,oracles,controls
d=json.loads((results/'matrix.json').read_text())
dev,val=d['dev-A'],d['validation-A']
fast=min(480/d[k]['worker'] for k in oracles)
verify=min(600/d[k]['time'] for k in oracles)
total=min(600/d[k]['full'] for k in oracles)
metrics=['Origin','Seeder','Route','Carrier','Joint seeding']
limits=[.142,.0915,.135,.113,.0915]
families=['Organ preference','Ancestral return','Multifurcation','Parallel spread','Scale and threshold','Calibration contrast']
all_margins=dev['margins']+val['margins']
lines=[]
def out(s):lines.append(s)
out(f"""# Role A engineering report, Round 1

## Result

Both suites scored 1.0 twice. The maximum worker time left a {fast:.2f}× margin against 480 seconds. The full verifier retained {verify:.2f}× against 600 seconds, or {total:.2f}× including container startup, solution installation and container removal as measured by the wrapper. All five pooled ceilings and all six individual regime risks had {min(all_margins):.2f}% to {max(all_margins):.2f}% headroom. All six negative controls scored 0.0. This is a mechanical discrimination result. There has been no new frontier-model trial or independent Round 1 Role B evaluation.

## Why the previous solution fails

The archived solver compressed four unconditional arrays into six histories per patient. Shared calibration and the biological definitions still apply. The assay archive now has to preserve the joint distribution of the three seeding indicators and support posterior inference throughout a specimen's lifetime. The marker selection criterion counts pairs of eligible labeled trees. Deduplicating equal scores changes those counts. Correlated specimen quality, outcome-dependent assay order and irreversible consumption make later evidence depend on earlier results. Conditioning on a branch changes relative probabilities across marker combinations. Cancellations in the baseline marginal errors need not survive this change. A clone pair can have incorrect joint activity even when both single-clone probabilities are right.

Each archive is submitted only once. All 15 observation prefixes are scored from those same submitted weights. The shared capacity of 288 rows for 24 patients, with a local limit of 20, makes allocating an extra history to one patient a decision that can constrain another. Both runtime and memory are bounded. No access to future results or hidden assay draws is available. This is an exhaustive prospective stress test with fixed assay laws.

The benchmark retains the upstream CPU tree expansion, strict witness cutoff, multigraph parsimony, ancestral recurrences, biological scores, batch Pareto filter and cohort calibration. The driver and immutable module prefixes are unchanged. Every selected history is passed through the supplied scoring code. The serial assays and limits are synthetic research extensions. See PROVENANCE.md and UPSTREAM-LICENSE for the code locations and scope. No clinical samples, external profiles or model weights enter the task.

## Reference implementation and independent checks

The compiled tree search charges excess costs above conditional subtree minima. It tracks directed routes and ancestor masks and retains distinct labelings through strict dominance pruning. The native Pareto filter selects surviving score triples. The calibration fit accounts for multiplicity and optimizes on the closed simplex.

The archive solver centers features within each signature. Given conserved signature mass, the full distribution determines every prefix normalizer. Summing outer products of the normalized likelihood vectors with the contract's prefix weights gives a small quadratic form coupling the eight signatures. A three-start search uses within-signature exchanges, incremental support additions and constrained mass refits. It generates alternative sizes per patient. A finite budget optimization then chooses one option per patient. The discrete approximation is heuristic, with no assertion of global optimality.

The grader is a Round 1 adaptation of the earlier independent reference. Its C++ search uses an absolute subtree-cost bound and counts repeats by union of ancestral sets. It recomputes calibration and checks the returned labelings, certificates and marker mass against the complete population. It traverses the observation tree with separate quality masses and computes the two sets of normalized posterior expectations directly. It also scores valid panels when the mass check fails. Reference targets are independent of the submitted solver and its predictions.

The private audit independently enumerated 31,509 assignments on 96 small trees. Of these, 8,774 contained ancestral repeats. Both searches matched all 204 eligible labelings, and recurrence counts agreed exactly. Direct enumeration of history pairs verified marker ties. A reversed distribution check compared all five posterior errors and signature discrepancies. Summation of full-path probabilities verified all 120 prefix likelihoods across eight signatures. The audit also checked normalized samples and complete witness coverage on both scored suites, all boundary cases and temporal fixtures. It caught an overfilled sample in a cutoff fixture and an absent site in the parallel recurrence fixture. Both were corrected before the final matrix. The scored patient banks and all limits remained unchanged.

## Workload and execution

The prescribed ARM64 compbio-gpu base runs on two CPUs with no GPU request. The image tag is bmebench-a-bme-187-naturemethod-inferring-cancer-type:r1. Each Docker run uses automatic removal, two cores, all four specified thread caps of two, a 3 GiB memory and swap ceiling, offline networking and an exit trap. The grader runs numeric libraries with one thread per process. The public smoke case is a single shape check.

The main bank uses seed 48103. Seed 798413 was generated after the limits were fixed. Each bank has 30 cohorts of 24 patients in six regimes. All 1,440 scored patient seeds are distinct. Fixed interface fixtures and direct recurrence audits are common to both. Private sampling stratifies by topology, observation and prior settings, selecting populations of 320–3,500 eligible histories with multiple parsimony triples. A subset of the return regime must have ancestral repeats on the front. Sampling uses only the inputs and reference populations. Early pilot runs used 18 cohorts. The final five cohorts per regime stabilize the regime estimates.

| Run | Reward | Checks | Worker s | Verifier s | Full s | Worker peak MiB | Output bytes |
|---|---:|---:|---:|---:|---:|---:|---:|""")
for k in oracles:
    r=d[k]
    out(f"| {k} | {r['reward']} | {r['passed']}/{r['total']} | {r['worker']:.3f} | {r['time']:.3f} | {r['full']} | {r['peak']} | {r['size']:,} |")
for name,r in [('Development',dev),('Validation',val)]:
    out(f"""
{name} had {r['histories']:,} eligible histories and {r['rows']:,} submitted rows. Panels ranged from {r['min_rows']} to {r['max_rows']} rows. {r['over12']} patients used more than 12 rows. Maximum calibration and joint mass errors were {r['max_theta_error']:.3g} and {r['max_mass_gap']:.3g}. The two scored-output SHA-256 hashes matched at `{r['sha']}`.""")
out("""
## Acceptance margins

Headroom equals 100 × (1 − value / limit). The six risk values already include the contract's scales and regime factors. Tolerances for exact model reproduction, hard capacity limits and resource budgets are independent checks.

| Axis | Limit | Dev | Margin | Fresh | Margin |
|---|---:|---:|---:|---:|---:|""")
for j,(name,limit,x,y) in enumerate(zip(metrics+families,limits+[1]*6,dev['pooled']+dev['risks'],val['pooled']+val['risks'])):
    out(f"| {name} | {limit:g} | {x:.7f} | {dev['margins'][j]:.2f}% | {y:.7f} | {val['margins'][j]:.2f}% |")
out("""
## Preserved winner and controls

recover.py replays the file edits from trajectory steps 10, 11, 12, 16, 35, 46, 53 and 59 of the recorded winning trial on the original starter. The four resulting files are in a-controls/r0_winner. The replay against the archived Round 0 verifier received 1.0 with 32/32 checks and reproduced all four original errors (0.037485, 0.020838, 0.011717, 0.019364) and maximum risk 0.536166. The same sources and signatures run unchanged against Round 1.

| Control | Reward | Passed | Origin | Seeder | Route | Carrier | Joint | Patients failing mass | Regimes over risk |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|""")
for k in controls:
    r=d[k]
    row=[k,str(r['reward']),f"{r['passed']}/{r['total']}"]+([f'{x:.6f}' for x in r['pooled']]+[str(r['mass_failures']),str(r['risk_fail'])] if 'pooled' in r else ['—']*7)
    out('| '+' | '.join(row)+' |')
out("""
The winner passed the recurrence audits and calibration. Its 720 joint mass failures, five pooled failures and six regime failures are independent of interface compatibility.

The strong baseline computes the same exact population, calibration, adaptive observation likelihoods and signature constraints as the oracle. It starts with one weighted medoid per signature and greedily adds representatives to minimize weighted nearest-representative distortion, with a bounded candidate list for large classes. It then jointly refits positive weights against all epochs. All 30 functional cohort checks passed. The distortion objective still lost posterior information in every regime.

The static control keeps marker conservation, calibration, multi-start exchanges and shared allocation while fitting unconditional moments. The two-stage control uses all prefixes through the second assay. It passed 56 of 57 checks, including all six regime ceilings. Its pooled route error of 0.147352 exceeded 0.135. This isolates the effect of ignoring the third assay and demonstrates that the pooled test adds discrimination. The standalone control computes correct predictions and replacement certificates with a separate scorer. Only the immutable driver checks reject it. The untouched starter fails at the missing implementation.

| Regime | Winner | Strong | Static | Two stages |
|---|---:|---:|---:|---:|""")
for i,name in enumerate(families):
    out('| '+name+' | '+' | '.join(f"{d[k]['risks'][i]:.5f}" for k in controls[:4])+' |')
out("""
## Reproduction

For a complete serial rerun use `./verify-round.sh`. For individual runs build with `./run.sh build` here. The commands `./run.sh oracle final-dev-A` and `./run.sh oracle final-validation-A 798413` exercise the two banks. Replace A with B for repeats. The retained validation bank can be regenerated using `./run.sh generate bank-798413 798413`. The main bank is tests/bank.py. Regenerate a comparison with `./run.sh generate train 48103`. Use `./run.sh audit independent` for the exhaustive checks and `./run.sh replay replay` for the archived positive replay. For controls pass the table name as the first argument and the corresponding results/matrix.json label as the second. Run `python3 check.py` to enforce the receipts, exact hashes, margins and runtime gates. The verifier is tests/test.sh in every acceptance run. The run logs and full-precision per-regime values are preserved in results. The task manifest is results/task.sha256. After verification remove the temporary tag with `docker rmi -f bmebench-a-bme-187-naturemethod-inferring-cancer-type:r1 || true`.

The public handoff lists the eight public hashes. The complete task tree passed the anonymity scan. Keep prior B and C reviews as historical Round 0 records. The next independent review should use the new public contract.""")
(here/'A-REPORT.md').write_text('\n'.join(lines)+'\n')
s=json.loads((here/'round0/A-STATUS.json').read_text())
s['real_system_mechanisms']+=['irreversible serial assay conditioning with shared specimen quality','joint seeding signature conservation','cohort-wide history capacity allocation']
s.update(status='ready_for_b',round=1,wrong_controls_failed=len(controls),strong_baseline_failed_regimes=d[controls[1]]['risk_fail'],
         r0_winner_reward=d['r0_winner']['reward'],r0_replay_reward=d['replay']['reward'],control_rewards={k:d[k]['reward'] for k in controls},
         oracle_rewards={k:d[k]['reward'] for k in oracles},headroom_pct=[round(min(all_margins),3),round(max(all_margins),3)],
         min_runtime_factor=round(min(fast,verify,total),3),deterministic=True,receipts='results/matrix.json',dev_seed=48103,validation_seed=798413)
(here/'A-STATUS.json').write_text(json.dumps(s,indent=2)+'\n')
