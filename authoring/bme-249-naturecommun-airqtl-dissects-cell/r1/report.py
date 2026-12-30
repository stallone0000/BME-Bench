from check import *
a=root.parent
id=a.name
dev,fresh=result('dev1'),result('fresh1')
controls=['r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
names=['dev1','dev2','fresh1','fresh2']
margins=[]
durations=[]
def metric(r,k): return next(c['metrics'] for c in r['cases'] if c['name']==k)

doc="""# Role A engineering report, Round 1

## Scope and grounding

The task estimates signed joint cis effects from repeated single-cell measurements in two states. Both upstream functions remain byte-for-byte excerpts from the checked-out revision in PROVENANCE.md. The fixed bridge uses count-scaled kinship decomposition and the projected product for every gene. A dense expanded-cell reference agreed within 1e-13 on Gram, score and energy (r1/engine.log). The small public shape check returned (36, 2, 6). The anonymized task tree contains no added assets. Harbor 0.28.0 parsed the configuration. Runs below used the actual test.sh in ARM64 Docker. Harbor orchestration and independent blind validation remain with Role B.

The simulated sample-sheet corruption and the alignment target are benchmark extensions. No real donor identity is involved. Whole expression libraries, their depths and their quality values move together. Independently wrong manifests can disagree across states. A shared sample-sheet error can leave a pair internally consistent and still point to the wrong genotype. The states exchange which manifest is more reliable. Within each regime four independent cohorts combine different donor counts with these two orientations. The regimes stress high linkage, clustered ancestry, imbalanced recovery, quality drift with bursts, shared mislabeling, and heterogeneous precision with collinearity. Each cohort has 2,560 genes. There are 61,440 gene panels per suite.

The first output is measured against the true donor-aligned pre-technical expression after removal of gene-state offsets. Removing all donor variation at this point destroys the location target. Downstream, the nuisance model must account for variation that belongs in the location target but would bias conditional effects. Shrinking estimates protects nulls and suppresses spurious state differences at the expense of real associations. Pool and maximum regime errors are measured separately on all six axes. Determinism, permutation, orientation, staging, protected prefixes and isolated interfaces are additional checks.

## Reference and control design

The reference uses robust within-library regression, residual transcriptome matching across states, then iterative one-to-one assignment against the genotype panel. Both sum and difference expressions provide local cis evidence after population correction. The assignment subtracts each donor's own contribution from every candidate prediction. Otherwise a mismatched library could supply evidence for its own incorrect slot. The working covariance accounts for the engine retaining the original count diagonal. Only the projected statistics pass into sparse model averaging over joint effect configurations. Neither extension accesses hidden labels, regimes or seeds.

The archived trial ending iXErdz5 provided all four editing commands. The replay in a-controls/r0_winner reconstructs both final modules including the post-smoke fixes. The archived verifier scored 37/37 with 1.0 and matched all 60 original numerical outcomes exactly (r1/original-winner.json, r1/replay-r0.log). Round 1 preserves the signatures, bridge, protected kernels and output shapes. The same winning files ran unchanged.

The upgraded baseline uses the reference's burst handling, robust nonlinear adjustment, paired residual matching, corrected precision and program estimation. It chooses the more reliable manifest by aggregate cis evidence and uses the winner's adaptive sparse joint effect estimator. It cannot reconcile shared identity errors through that choice alone. The static control uses quality covariates, fixed covariance and joint ridge. The standalone control routes evaluation through a working direct ridge predictor, runs smoke and fails the protected driver check. The untouched starter raises at the extension points.

|Control|Reward|Checks passed|Regimes failed|Accuracy gates failed|
|---|---:|---:|---:|---:|
"""
for n in controls:
    r=result(n)
    def failures(key):
        fam=r['families'].get(key)
        return f"{fam['fail']}/{fam['total']}" if fam and fam['total']>=6 else 'n/a'
    doc+=f"|{n}|{r['reward']}|{r['counts']['pass']}/{r['counts']['total']}|{failures('regime_ceilings')}|{failures('contract_24cohort_sla')}|\n"
doc+="""
The three numerical controls completed all cohorts and passed the two resource checks. Even if location were omitted, the replay and upgraded baseline each exceed all eight shared, restricted, reversed and false-difference limits. The winner suppresses null effects by losing most true signal. Its pooled reversal error is 0.352733 against 0.0645. The driver replacement and unimplemented starter fail before a numerical score can be computed.

## Calibration and validation

Earlier 12-cohort pilots are retained separately from final measurements. Two pilot suites used base seeds 5290163 and 83297144. Additional runs with 2668007896, 6089305 and 3930363252 all earned 1.0. Their margins fell outside the desired band, including 24.4% on false differences and a later 6.4% worst false-difference margin. Two-cohort maxima were sensitive to sparse false discoveries. The final suite doubles replication and keeps independent false-difference and null locks. Each suite uses base offsets 0 through 11 and repeats these offsets at base + 78006981. The first two pilots form the development set. A 24-cohort calibration with base 591385464 earned 1.0 with 25.7% worst-null headroom. We tightened the null pool and maximum limits to 0.0195 and 0.0240 before fresh validation. The final validation base was drawn using system randomness after hashing the task. Only the base in the private container copy changes. Earlier pilots were calibration data. Headroom percentages describe these measured suites and are not a guarantee for arbitrary new simulations.

|Run|Base|Reward|Checks|Seconds|400 s / time|Peak MiB|RSS margin|
|---|---:|---:|---:|---:|---:|---:|---:|
"""
for n in names:
    r=result(n)
    seed=(root/'fresh.seed').read_text().strip() if 'fresh' in n else '5290163'
    sec=r['cases'][-1]['metrics']['elapsed_sec']
    durations.append(sec)
    rss=r['cases'][-2]['metrics']['peak_rss_mib']
    doc+=f"|{n}|{seed}|{r['reward']}|{r['counts']['pass']}/{r['counts']['total']}|{sec}|{400/sec:.2f}×|{rss}|{100*(1-rss/384):.2f}%|\n"
doc+="""
The two runs of each suite match exactly on all 144 unrounded cohort errors. Wall time includes probes and generation. RSS uses the larger of parent and child peak RSS. Margins equal 100 × (1 − measured / limit). Values below are rounded for display.

|Metric|Limit|Dev|Margin|Fresh|Margin|Winner|Upgraded|
|---|---:|---:|---:|---:|---:|---:|---:|
"""
for key in axis:
    for stat in ['pool','worst']:
        k=f'sla_{key}_{stat}'
        u,v,w,x=[metric(r,k) for r in [dev,fresh,result(controls[0]),result(controls[1])]]
        margins.extend([u['headroom_pct'],v['headroom_pct']])
        doc+=f"|{key} {stat}|{u['limit']}|{u[stat]:.6f}|{u['headroom_pct']:.2f}%|{v[stat]:.6f}|{v['headroom_pct']:.2f}%|{w[stat]:.6f}|{x[stat]:.6f}|\n"
doc+="""
## Reproduction

The private directory r1 contains frozen.sha256, build.log, fresh.seed, full per-run logs and JSON, run, grade, and check.py. Build the task environment using the exact tag bmebench-a-bme-249-naturecommun-airqtl-dissects-cell:r1. From r1 run ./grade oracle dev1 and ./grade oracle fresh1 "$(cat fresh.seed)" with new output names for repeats. For a control pass its table name as the first argument and the desired output stem as the second. The launcher disables networking, uses two CPUs, caps all four numerical thread settings at two, applies a 3 GiB container cap, and removes its named container on exit. The scored peak RSS gate is much smaller. Run python3 check.py to audit the stored evidence. The public file hashes are in PUBLIC-HANDOFF.md. The old B and C reports and top-level historical logs refer to Round 0. Use r1 for current evidence.
"""
(a/'A-REPORT.md').write_text(doc)
status=json.loads((a/'r0-reports/A-STATUS.json').read_text())
status.update(status='ready_for_b',round=1,wrong_controls_failed=5,strong_baseline_failed_regimes=6,
    r0_winner_reward=0.0,dev_reward=1.0,fresh_reward=1.0,cohorts_per_suite=24,
    oracle_repeats_per_suite=2,margin_range_pct=[min(margins),max(margins)],
    minimum_runtime_multiple=round(400/max(durations),2),evidence='r1/check.py')
status['real_system_mechanisms'].append("coupled library identity reconciliation and heteroskedastic donor-state inference")
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
