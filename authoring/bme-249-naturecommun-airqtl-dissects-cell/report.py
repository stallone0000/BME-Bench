from pathlib import Path
import json,re,ast
spec=json.loads(Path('seed_spec.json').read_text())
root=Path('../../tasks')/spec['task_id']
code=(root/'tests/grade.py').read_text()
limits=[ast.literal_eval(re.search(key+r' = np.array\((.*)\)',code)[1]) for key in ('LIMIT','WORST')]
keys=['shared','restricted','reversed','null','false difference']
def read(name):
    lines=Path(name+'.log').read_text().splitlines()
    data={line.split()[0]:list(map(float,line.split()[1:])) for line in lines if line.startswith(('pool ','max ')) or re.match(r'^\d+ ',line)}
    seconds=float(next(x for x in lines if x.startswith('real')).split('m')[1][:-1])
    return data,seconds,int(lines[-1]),float(lines[-2])
def flags(data):
    return [[keys[j] for j in range(5) if data[str(i)][j]>limits[1][j]] for i in range(12)]
def nums(xs):
    return ' | '.join(f'{x:.8f}' for x in xs)
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
out=[]
write=out.append
write("""# Round 0 engineering report

## System and scope

This task estimates conditional cis dosage effects in paired cell states. See PROVENANCE.md for the full-text version, equation mapping and exact Git revision. The 12 synthetic cohorts each contain 4,096 local six-variant panels, 96–120 genotyped donors and two repeated-cell states. The task uses post-normalization log expression and tests fine-resolution inference under LD. It neither uses patient data nor asserts clinical validity. There is no GPU requirement.

The fixed bridge reads the protected Python prefixes and executes the original kinship.eigen and heritability.prod on every cohort. Counts scale the donor-state spectrum and the transformed product supplies the precision correction used for every subsequent dosage product. Both extensions are installed inside the corresponding upstream modules. A fresh process sees only projected Gram matrices, scores, energy and rank information for the second stage. The verifier stages only the two modules and the hashed bridge. Predictions from an unrelated script cannot enter grading. A separate integrity probe installed the oracle then replaced the protected product with an uncorrected return. It scored 0.0 before inference (altered_core.log). The smoke check returned (36, 2, 6). A separate expanded cell-space GLS comparison using a dense correlated group covariance, variable repeats and duplicate covariates gave the following discrepancies.

```
"""+Path('engine.log').read_text().strip()+"""
```

The reference estimates nonlinear quality effects from within-group variation, bounds extreme residuals, and estimates shared programs in paired covariance coordinates. It models shared and state-specific donor noise separately. It then integrates over competing null, one- and two-variant supports, two signs, four biological patterns and a grid of magnitudes. Each support uses the projected joint likelihood with variance integrated out. The outputs average effects over supports. The prior is a benchmark choice based on the described sparse architecture. It uses no locus labels, seeds or regime indices. Numerical tests measure effect recovery, null leakage and apparent differential regulation. A solver that merges both states suppresses real reversals. Weaker shrinkage can rescue low signal effects at the cost of more null leakage.

## Execution

Harbor 0.28.0 parsed task.toml. The runs used the requested ARM64 Docker image and tag with networking disabled, a 3 GiB cgroup cap, two CPUs and all four thread variables set to two. Scripts run and verify here record the commands. Build log is build.log. The grade script receives a different seed in its private container copy only for the stress suite. The first pilot stress seed 783164109 gave 0.0974644 worst reversal error against 0.110. At 0.115 the next calibration suite (2853533611) had 25.36% headroom on this one maximum. The final ceiling is 0.112, set before drawing the new independent seed. Both preliminary suites passed the final reward gates, though the first pilot would have only 12.98% margin at its worst reversal. The per-cohort maximum of this rare class has more sampling variability than the pooled scores. All other limits and oracle code remained unchanged. The final trials below are post-freeze runs, including the full verifier. Timings exclude image build. Headroom is 100 × (limit − measured) / limit. Each maximum gate is evaluated across the 12 cohort scores.

|Suite and run|Reward|Seconds|Peak MiB|Timeout multiple|
|---|---:|---:|---:|---:|""")
scores=[]
for suite,seed in [('dev',741092),('fresh',2433393468)]:
    trials=[read(suite+'-'+str(j)) for j in [1,2]]
    assert trials[0][0]==trials[1][0]
    scores.append(trials[0][0])
    for j,(data,seconds,mem,reward) in enumerate(trials,1):
        assert reward==1 and mem<3*2**30 and seconds<=120
        write(f'|{suite} {seed} run {j}|{reward}|{seconds}|{mem/2**20:.2f}|{600/seconds:.1f}×|')
write("""
Both repetitions agreed exactly on all 60 reported cohort scores and summary rows within each suite. Discrete requirements have no percentage slack. Both cohort sets passed 12/12 interfaces and 60/60 individual error bounds on both runs, with five of five pooled gates met.

|Axis|Gate|Limit|Dev|Margin|Fresh|Margin|
|---|---|---:|---:|---:|---:|---:|""")
margins=[]
for j,k in enumerate(keys):
    for row,limits1 in zip(('pool','max'),limits):
        t=limits1[j]
        line=f'|{k}|{row}|{t}|'
        for data in scores:
            x=data[row][j]
            h=100*(1-x/t)
            margins.append(h)
            line+=f'{x:.8f}|{h:.2f}%|'
        write(line)
write("""
## Controls

The standalone program fits paired donor ridge effects in a separate file. Like the untouched starter it fails the required prepare interface. The static implementation uses simple group means, linear quality adjustment, independent covariance and ridge. The strong solver uses the entire reference robust front end, joint generalized least squares with LD, gene-specific residual variance, full two-state sampling covariance per variant, and multivariate Gaussian spike-and-slab shrinkage with mixture weights fitted by 30 EM iterations. It models shared, restricted, opposing and null components. It does not jointly average over linked causal supports. This is a numerical control, not an actual frontier model trial.

|Control|Reward|Pooled failures|Cohorts over a ceiling|Cohorts over at least two|
|---|---:|---:|---:|---:|""")
for name in controls:
    data,_,_,reward=read(name)
    assert reward==0
    if data:
        fails=flags(data)
        double=sum(len(v)>=2 for v in fails)
        write(f'|{name}|0.0|{sum(x>t for x,t in zip(data["pool"],limits[0]))}/5|{sum(map(bool,fails))}/12|{double}/12|')
    else:
        write(f'|{name}|0.0|interface failure|—|—|')
write("""
|Control and gate|Shared|Restricted|Reversed|Null|False difference|
|---|---:|---:|---:|---:|---:|""")
for name in controls[-2:]:
    for row in ('pool','max'):
        write(f'|{name} {row}|{nums(read(name)[0][row])}|')
write("""
|Index|Dominant stress|Strong solver ceiling failures|
|---:|---|---|""")
labels=['paired reference','strong LD','admixture','unequal state yield','many latent programs','extreme cells','paired donor and state variation','noisy linked multiple signals','stratified state imbalance','low yield and high factor rank','LD with extreme cells','multiple signals and variable yield']
for i,f in enumerate(fails):
    write(f'|{i}|{labels[i]}|{", ".join(f) or "none"}|')
write("""
Full precision logs are adjacent to this report. The contract pins axes, units, allele and state coding, contiguous half-open groups, nuisance rank tolerance, bounds, ties, class membership and averaging order. No clock, causal time window or spatial padding is involved. Anonymity applies to the task contents. Keep UPSTREAM-LICENSE with any redistribution of the full source package.""")
print(min(margins),max(margins),double)
Path('A-REPORT.md').write_text('\n'.join(out)+'\n')
assert double>=4 and min(margins)>=15 and max(margins)<=24
Path('A-STATUS.json').write_text(json.dumps(dict(status='ready_for_b',task_id=spec['task_id'],subdomain=spec['subdomain'],stack=spec['stack'],gpu_required=False,repo_url=spec['repo_url'],commit_sha=spec['head_sha'],real_system_mechanisms=['count-scaled reduced kinship SVD','mixed-model precision correction with projected covariates','paired-state cis dosage inference under LD and latent donor programs'],wrong_controls_failed=4,strong_baseline_failed_regimes=double),indent=2)+'\n')
