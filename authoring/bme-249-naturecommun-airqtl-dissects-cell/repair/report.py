"""Generate the repair record from measured Docker results."""
from check import *

def resource(r):
    c = data(r)
    return c['wall_time_le_400s']['elapsed_sec'], c['peak_rss_le_384mib']['peak_rss_mib']

def frac(c):
    return f"{c['pass']}/{c['total']}"

def failures(r):
    return [f['fail'] for g,f in r['families'].items() if g.startswith('regime_') and f['total']==10]

doc = """# Role A repair of the paired-state cis panel

## Finding and change

Role B's Round 1 Harbor receipt recorded 87/88 with a single failure at 392.66 MiB. Role C's earlier audit predates the sample-sheet changes. The current benchmark uses the six-regime, 24-cohort verifier. A local replay of asymmetric recovery cohort 3 (seed 20261433, 104 donors, 2560 genes, state totals 2066 and 469) reproduced 391.46 MiB in the original child. On the repaired path the same child peaked at 182.06 MiB and the parent at 208.58 MiB. With all 208 libraries at 32 cells the complete bridge used 250.44 MiB in the child and 239.95 MiB in the parent. This last probe tests shape and memory only.

Only `solution/prepare.py` changed in the task. Its per-cell float64 sum of squares no longer builds a full float64 copy. A single burst mask, within-library design and projection apply across the state. Robust fitting runs four bounded updates per 256-gene block. The fitted locations and scatter have only one column per library. The last partial block gets its actual gene weight. The maximum location difference on 36, 255, 256, 257, 513, 2560 and 4096 gene probes was 4.45e-16 or less. Scatter agreed exactly. The probes included tied minima and a single surviving cell.

## Scientific execution and integrity

The original count-scaled SVD in kinship.eigen and precision correction in heritability.prod match the pinned source in PROVENANCE.md. The first extension reconciles paired libraries against local dosage evidence with leave-one-donor-out predictions, estimates broad expression programs and accounts for the fixed count diagonal. The bridge projects the repeated-observation model against state intercepts and nuisance columns. A dense expanded-cell check agreed to within 1e-13 for the Gram matrices, cross products and energies. Only the projected statistics and degrees of freedom reach the second worker. Sparse model averaging weighs shared, restricted, reversed and null effects jointly across linked variants. The protected engine executed each kernel once per call for 31 evaluations in every oracle run.

The eight public hashes, three verifier files, inference extension and installer match the pre-repair snapshot. The scan covered all 14 files. No identifying strings, symlinks or archives were found. The existing contract fixes the true and nominal group axes, original count diagonal, half-open cell intervals, coded allele direction, tied variants, units and inclusive limits. No time grid applies. The public smoke result was (36, 2, 6). Harbor 0.28.0 parsed the CPU-only configuration. The post-repair runs used test.sh directly in offline ARM64 Docker with two CPUs, numerical thread caps of two and a 3 GiB cgroup limit. The RSS limit stayed at 384 MiB.

## Docker evidence

"""
doc += f"The maximum change among 144 unrounded errors from the pre-repair Harbor receipt was {delta:.4g}. Repeated runs within each suite agreed exactly on all non-resource check records.\n\n"
doc += """The development run uses Role B's frozen tests. Fresh changes only the seed base in a disposable container. Compound applies six additional private combinations to the same generator, with separate seeds and unchanged scoring. These pair linkage with quality drift, ancestry with shared swaps, unequal recovery with bursts, quality drift with heterogeneous noise, shared swaps with linkage, and variable precision with ancestry and depth. Cell noise is scaled by 1.14 and state noise by 0.78. These are supplemental experiments. The published suite retains its six original regime gates. Seeds use base + 100 × regime index + cohort index. All three sets are disjoint.

|Run|Base|Reward|Checks|Wall s|400 s / time|600 s / time|RSS MiB|RSS margin|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
"""
names = [s+i for s in suites for i in '12']
names.append('affinity')
for n in names:
    r=runs[n]
    sec,rss=resource(r)
    doc+=f"|{n}|{suites['fresh' if n=='affinity' else n[:-1]]}|{r['reward']}|{frac(r['counts'])}|{sec:.3f}|{400/sec:.2f}×|{600/sec:.2f}×|{rss:.2f}|{100*(1-rss/384):.2f}%|\n"
doc+="""
Accuracy headroom is 100 × (1 − error / limit). The table uses the unrounded four-cohort regime means before pooling or taking maxima. Each cell lists the error and the headroom. The published limits were kept fixed.

|Metric|Gate|Limit|Development|Fresh|Compound|
|---|---|---:|---:|---:|---:|
"""
for metric,row in zip(metrics,rows):
    for kind in ['pool','worst']:
        values=[data(runs[s+'1'])[kind+'_'+metric] for s in suites]
        doc+=f"|{row[1]}|{kind}|{values[0]['limit']}|"+'|'.join(f"{v[kind]:.6f} ({v['headroom_pct']:.2f}%)" for v in values)+'|\n'
doc+="""
All oracle runs passed integrity and engine tracing (7/7), interface and edge probes (4/4), invariances (3/3), six regime families (60/60), aggregate accuracy (12/12) and resources (2/2). The repeat maximum change was zero against 1e-9. Permutation and allele-recoding RMS were below 2e-15 against 0.005. Isolated inference had correlation 0.974 and null RMS 0.0303.

## Controls on the frozen suite

The upgraded control in a-controls/pair.py received the same memory repair. It matches across states and selects the manifest with stronger aggregate cis evidence. It uses the archived winner's adaptive joint estimator but lacks the iterative donor correction needed when both manifests share errors. The static estimator uses quality adjustment and joint ridge. The standalone prediction passed smoke before the protected bridge check rejected it. The untouched starter raised at the extension point. The archived winner is replayed unchanged.

|Control|Reward|Checks|Missed axes by regime in contract order|Aggregate failures|Wall s|RSS MiB|
|---|---:|---:|---|---:|---:|---:|
"""
for n in controls:
    r=runs[n]
    fail=failures(r)
    sec,rss=resource(r)
    ngates=str(r['families']['accuracy_aggregate_gates']['fail'])+'/12' if fail else 'n/a'
    doc+=f"|{n}|{r['reward']}|{frac(r['counts'])}|{', '.join(map(str,fail)) or 'n/a'}|{ngates}|{sec:.3f}|{rss:.2f}|\n"
doc+="""
|Strong baseline metric|Pooled error|Worst regime error|
|---|---:|---:|
"""
base=data(runs['strong_competent_baseline'])
for metric,row in zip(metrics,rows):
    doc+=f"|{row[1]}|{base['pool_'+metric]['pool']:.6f}|{base['worst_'+metric]['worst']:.6f}|\n"
doc+='\n'+(root/'qualification.md').read_text()
doc+="""
## Reproduction

Build environment/ with the tag `bmebench-a-bme-249-naturecommun-airqtl-dissects-cell:dev`. From repair/ run `./grade oracle dev1`, `./grade oracle fresh1 "$(cat fresh.seed)"` and `./grade oracle compound1 "$(cat compound.seed)" compound`. Repeat with output names ending in 2. For each control supply the table name as both arguments. Use `python3 -B check.py` for an offline audit. Run `./reproduce` for focused regression probes and `AFFINITY=15,16 ./grade oracle affinity "$(cat fresh.seed)"` for the timing diagnostic. The log files include reward.txt on their last line. The corresponding JSON files contain the raw verifier records. See before.log, after.log, regression.log and harbor-before.json for the original defect and regression evidence. The earlier Role A report and status are archived in repair/. B and C records remain independent.
"""
(a/'A-REPORT.md').write_text(doc)
status=json.loads((root/'A-STATUS.before.json').read_text())
def margins(name):
    return {c['name']:round(c['metrics']['headroom_pct'],3) for c in runs[name]['cases'] if c['family']=='accuracy_aggregate_gates'}
all_margins=[val for s in suites for val in margins(s+'1').values()]
assert min(all_margins)>=15
assert all(15<=margins('compound1')[k]<=24 for k in ['pool_aligned_location','pool_reversed','worst_reversed','pool_null_both'])
status.update(
    status='ready_for_b',repair='ORACLE_EXCEEDS_CONTRACT_RSS_LIMIT',
    wrong_controls_failed=len(controls),
    strong_baseline_failed_regimes=sum(v>=2 for v in failures(runs['strong_competent_baseline'])),
    dev_reward=runs['dev1']['reward'], fresh_reward=runs['fresh1']['reward'],
    r0_winner_reward=runs['r0_winner']['reward'],
    docker_oracle_checks_passed=88, docker_oracle_checks_total=88,
    public_and_verifier_unchanged=True, suite_seed_bases=suites,
    docker_runs={n:dict(reward=runs[n]['reward'],seconds=resource(runs[n])[0],rss_mib=resource(runs[n])[1]) for n in names},
    counterexample_worker_mib=dict(before=391.46,after=182.06),
    margin_range_pct=[min(all_margins),max(all_margins)],
    headroom_pct={s:margins(s+'1') for s in suites},
    minimum_runtime_multiple=round(400/max(resource(runs[n])[0] for n in names),3),
    minimum_verifier_timeout_multiple=round(600/max(resource(runs[n])[0] for n in names),3),
    fourfold_wall_margin_observed_all_runs=all(resource(runs[n])[0]<=100 for n in names),
    evidence='repair/check.py')
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
