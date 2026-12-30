from pathlib import Path
import json
a = Path(__file__).resolve().parent
seed = json.loads((a/'seed_spec.json').read_text())
def log(name):
    return (a/(name+'.log')).read_text().splitlines()
def values(rows,prefix):
    return [float(x) for x in next(r for r in rows if r.startswith(prefix))[len(prefix):].split()]
def masks(rows):
    return [''.join('LMDC'[int(i)] for i in row.split('fails')[1].split()) or 'pass'
            for row in rows if ' penalties ' in row]
one,two = log('oracle_1'),log('oracle_2')
assert one[:19]==two[:19] and one[-2]==two[-2]=='1.0'
assert masks(one)==['pass']*12
times=[values(rows,'seconds ')[0] for rows in (one,two)]
peaks=[int(rows[-1]) for rows in (one,two)]
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','limit_aware']
assert all(log(name)[-2]=='0.0' for name in controls)
counts=[sum(m!='pass' and len(m)>=2 for m in masks(log(name))) for name in controls]
assert counts[3]>=4 and counts[4]>=4
report=f"""# Round 0 report

Task `{a.name}` • T05_CSB • compbio-gpu • CPU only

The pinned C++ core passed the fit gate. This is an offline postprocessing and compression task for posterior cell genealogies. It exercises a paper analysis kernel and a sensitivity calculation on synthetic neutral trees. It makes no clinical performance claims. The full inference chain and real outbreak datasets are outside this benchmark.

## Architecture and scientific checks

The verifier rebuilds the fixed driver with a checked tree, time-dependent population integral and generic probe engine. It links the submissions in the ancestral prober, serial density and panel modules. Every draw takes the path through the original event ordering, active bundle bookkeeping, integrated exposure and probe accumulation. The reference modifies the upstream ancestral traversal to resolve full tip-set MRCAs and track inherited marker state through recurrent flips and missing subtrees. It uses the upstream serial merger-density loop twice. The corrected density ratio weights the ensemble. The revised curve also changes the entire joint probability trajectory. The density sees every branch while the marker channel can lose a whole subtree. The solution then optimizes one unweighted ordering for 8, 16 and 32 loaded draws. Four centered feature Gram matrices allow a seeded annealed exchange search across tiers and best-improvement refinement. See PROVENANCE.md for source locations and adaptations.

There are 192 candidate histories per case and 2,304 in all. The generator uses serial coalescent waiting times under varying demographic curves, family-biased pairing, conditional binary state paths and shared observed tip data. These are synthetic posterior-like ensembles, with no claim of exact chain sampling. The verifier independently locates ancestor marks via descendant sets and computes a joint grid of node dates, marker changes, population knots and probe times for the two different lineage counts. It recomputes all panel losses from its own probabilities. The initial independent check found and corrected an off-by-one stem count in the Python ancestry density. The final maximum errors are 7.77e−16 in probabilities and 2.08e−12 in log ratios. Both are far inside the numerical tolerances.

## Mechanical verification

Image `bmebench-a-{a.name}:dev` on linux/arm64, ID `sha256:7b040e2e4743ad3ee6092247bb3c0c49a0e4a6587f7ce56e0a1ef6863ca2ab18`. Built with network disabled. The one public smoke test passed on the starter. Each final trial ran in a fresh `docker run --rm` container with no network, two CPUs, 3 GiB RAM and swap combined, and no GPU. The private run.sh mounts one implementation as /solution and the verifier as /tests. The verifier uses /logs/verifier/reward.txt. Runs were direct Docker trials, without a Harbor agent session.

| Clean trial | Reward | Verifier seconds including compile | 600 s / runtime | Cgroup memory peak MiB |
|---|---:|---:|---:|---:|
"""
for i in range(2):
    report+=f'| {i+1} | 1.0 | {times[i]:.3f} | {600/times[i]:.2f}× | {peaks[i]/2**20:.2f} |\n'
report+="""
The per-case scores, overall scores, maximum errors as reported and failure masks agree across runs. All 12 cases passed. In each case 32 distinct indices were returned, with all prefixes valid, no shape, finiteness, bounds or mass violations, and zero immutable-file mismatches. These are exact pass/fail constraints with no percentage allowance. Numerical tolerances are correctness checks, separate from the four competing axes. There is no timing score.

## Quality margins

The G rows use the worst attained value over every case with that number of marked groups. Each case must meet its own row. Limits were fixed after optimizing the reference, then tested in fresh containers. The two margin columns use (limit − value) divided by the indicated denominator.

| Scope | Axis | Reference | Ceiling | % of ceiling | % of reference |
|---|---|---:|---:|---:|---:|
"""
for prefix, caps in [('pooled ',[.0435,.0444,.161,.0393]),('worst 5 ',[.038,.0475,.139,.0374]),('worst 6 ',[.0538,.0557,.1835,.0365]),('worst 7 ',[.0692,.0593,.270,.0691])]:
    for axis,y,c in zip(['Lineage exposure','Marker prevalence','Dispersion','Change'],values(one,prefix),caps):
        assert .15<1-y/c<.24 and .15<c/y-1<.24
        report+=f'| {prefix.strip().replace("worst ","G = ")} | {axis} | {y:.9f} | {c:.4f} | {100*(1-y/c):.2f}% | {100*(c/y-1):.2f}% |\n'
report+="""
## Final controls

All five returned 0.0. The first two fail on case 00 before panel grading, with maximum probability error 1 and log-ratio error 0.98393. The standalone Python program computes its own tree summaries and panel and runs on the smoke data. It leaves all linked code untouched. The static selector orders by posterior weight alone. Both search baselines use the correct upstream probability and density path, all four feature spaces and all three horizons. The designated strong baseline combines greedy forward selection with eight total starts and exhaustive best-improvement single exchanges across all tiers. The additional limit-aware control uses 24 starts and a penalty for approaching the published case ceilings. Neither depends on hidden case identities. Each graded loss below is a pooled mean. Full precision is in the adjacent run logs.

| Control | Reward | L | M | D | C | Cases failing ≥2 axes |
|---|---:|---:|---:|---:|---:|---:|
"""
for name,count in zip(controls,counts):
    nums=' | '.join(f'{x:.9f}' for x in values(log(name),'pooled ')) if name in controls[2:] else '— | — | — | —'
    report+=f'| {name} | 0.0 | {nums} | {count if name in controls[2:] else "unscored"} |\n'
report+="""
L denotes lineage exposure, M marker prevalence, D dispersion and C change. The table gives the failed per-case ceilings for each control reaching the panel check. The reference passed every row.

| ID | Synthetic stress | G | Static | Strong | Limit-aware |
|---|---|---:|---|---|---|
"""
labels=['Expanding population, late sampling','Decline with tied visits and repeated probe','Two waves and a step bottleneck','Oscillatory growth, diffuse collection','Staggered collections with high dropout','Large population and rare switches','Stepped expansion and recurrent switches','Rapid reversals with weak family structure','Synchronous visits through contraction and recovery','Deep ancestry, family-specific sampling dates','Alternating small populations, tied samples','Sharp rebound across a sampling gap']
for i,(label,g) in enumerate(zip(labels,[5,6,5,7,6,5,7,6,5,7,6,7])):
    report+=f'| {i:02d} | {label} | {g} | '+' | '.join(masks(log(n))[i] for n in controls[2:])+' |\n'
report+="""
## Calibration and scope

An initial full-trajectory objective had insufficient separation from local search. The final display couples three observation periods, a probe-level marginal, joint second moments and early-to-late shifts at all three loading sizes. Same-size cases share ceilings. A fixed seed and fixed iteration budget give reproducible compression. The public example checks only the interface. The baseline results establish discrimination against these implementations. A frontier-agent trial has not been run. Public hashes and the institutional license note are in PUBLIC-HANDOFF.md.
"""
(a/'A-REPORT.md').write_text(report)
status=dict(status='ready_for_b',task_id=a.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['serial coalescent ancestry density correction','timed marker histories with missing subtree pruning','joint marked ancestry and marker prevalence probes','progressive posterior tree compression'],wrong_controls_failed=len(controls),strong_baseline_failed_regimes=counts[3])
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
