from pathlib import Path
import os,re,json
os.chdir(Path(__file__).resolve().parent)
seed=json.loads(Path('seed_spec.json').read_text())
def log(name): return Path(name+'.log').read_text()
def extract(text,key):
    return re.search('^'+key+' (.*)$',text,re.M).group(1)
def numbers(row):
    return list(map(float,row.split()))
runs=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','oracle1','oracle2']
for i,k in enumerate(runs):
    assert extract(log(k),'reward')==('0.0' if i<4 else '1.0')
    assert extract(log(k),'status')=='0'
def rows(k):return [numbers(extract(log(k),'regime '+str(i))) for i in range(12)]
def pool(k):return numbers(extract(log(k),'pooled'))
oracle=rows('oracle1')
assert oracle==rows('oracle2') and pool('oracle1')==pool('oracle2')
harbor=next(Path('jobs/verify-local').glob('*/verifier/test-stdout.txt')).read_text()
digest=extract(harbor,'predictions')
assert digest==extract(log('oracle1'),'predictions')==extract(log('oracle2'),'predictions')
assert next(Path('jobs/verify-local').glob('*/verifier/reward.txt')).read_text().strip()=='1.0'
caps=[.00225,.00311,.102,.190,.528,.00546]
worst=[.00640,.00625,.134,.272,.735,.00685]
axes=['Inheritance','Crossover','Event','False discovery','Miss','Rate']
strong=runs[3]
def failures(k):
    return [[i for i,(m,u) in enumerate(zip(row,worst)) if m>u] for row in rows(k)]
f=failures(strong)
nfail=sum(len(i)>=2 for i in f)
assert nfail>=4 and all(i in [[],[0,1]] for i in f)
report="""# Round 0 engineering report

## Scope and integration

The candidate-enriched autosomal experiment tests three generations of transmissions after grandparental labeling. It focuses on the paper's recombination and repeat analysis. The platform observations are noisy lengths in bp from two assays plus a sparse transmitted allele in generation four. The primary assay has correlated slippage, with separate dropout and outlier errors. There is no use of participant data, commercial callers, external weights, training or network access. The observations are synthetic, and incidence in these panels has no population interpretation. See PROVENANCE.md for the supplied preprint versus the final article.

Every chromosome goes through panel.run. The trimmed Python inheritance code builds the sibling state basis, complements B/D carriage and computes the transition distance matrix from the original likelihood operator. The repeat helper computes both residual orderings for pure repeat lengths. Its general edit-distance dependency disappears because same-length copies of the same motif are identical. The learner extends both files, with the original operators retained in protected prefixes. Only these two sources and the pinned driver are imported from the submission. The verifier rejects unchanged starters. Isolated workers see the measurement panels and return bounded binary arrays. Only the parent process grades against simulated transmissions.

The reference marginalizes the assay errors, dropout, G4 evidence and possible signed changes. A locus shares orientation and bias across all children. Each parental marker can also be reversed for the whole family. The reference combines the two parental subset chains with a joint family likelihood at each locus. It factors the transitions by parent instead of forming a full 4096 by 4096 transition matrix for every gap. Forward and backward evidence give edge and origin probabilities. Removing the local likelihood before reweighting its conditional event hypotheses avoids counting a measurement twice. Rate calibration uses expected event counts, while exact calls require the correct parent and signed size. This creates competing incentives for smoothing and crossover localization, false discoveries and missed events, and hard calls and rate estimation.

The 12 fixed regimes each contain six independent chromosomes of 144 loci, alternating five and six siblings. Across the 72 chromosomes there are 114,048 origin labels, 113,256 interval labels, 55,962 callable trios and 6,265 true events. There are 1,062 masked trios. Marker coverage, per-sample quality, linkage gaps and assay reliability vary within chromosomes. Only a three-row schema check is public.

## Calibration

All losses are smaller-is-better. Margin is 100 × (limit − observed) / limit. The last two columns also show the excess of each limit over its corresponding score relative to the score. No metric is rounded for grading.

|Metric|Pooled|Limit|Margin|Worst regime|Worst score|Ceiling|Margin|Pooled excess|Worst excess|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
"""
for j,name in enumerate(axes):
    v=pool('oracle1')[j]
    w=max(row[j] for row in oracle)
    r=next(i for i,row in enumerate(oracle) if row[j]==w)
    u,z=caps[j],worst[j]
    head=[1-v/u,1-w/z,u/v-1,z/w-1]
    assert all(.15<=x<=.24 for x in head)
    report+=f'|{name}|{v:.10g}|{u:g}|{head[0]:.2%}|{r}|{w:.10g}|{z:g}|{head[1]:.2%}|{head[2]:.2%}|{head[3]:.2%}|\n'
report+="""
Discrete gates all pass on every reference chromosome. Both required edits, protected sources, shape, bounds, finite values, probability mass, first-interval zero, coverage mask and both marginal consistency bounds are mandatory. Every regime has positive calls. The reference makes 4,210 calls. The private invariants.log records one accepted valid response and eight rejected corruptions. In crosscheck.py, independent scalar enumeration over all 256 two-locus, two-child histories in each of four panels gives less than 8 × 10⁻¹⁶ maximum absolute disagreement for all three outputs.

## Control results

|Submission|Inheritance|Crossover|Event|False discovery|Miss|Rate|Failed pooled metrics|Regimes failing ≥2|Reward|
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
"""
for k in runs:
    if k in runs[:2]:
        report+=f'|{k}|—|—|—|—|—|—|Unmodified modules|N/A|0.0|\n'
    else:
        metrics='|'.join(f'{m:.10g}' for m in pool(k))
        bad=', '.join(name for name,v,c in zip(axes,pool(k),caps) if v>c) or 'None'
        report+=f'|{k}|{metrics}|{bad}|{sum(len(i)>=2 for i in failures(k))}|{extract(log(k),"reward")}|\n'
report+="""
The nop leaves the image unchanged. The standalone control computes a real trio estimate and runs the public smoke interface in its own process, leaving the installed modules untouched. Both fail before numerical grading. The decoupled control smooths markers with site-specific probabilities and assigns repeats per trio downstream. The strong control uses the full conditional assay and descendant model, exact four-state inference per child, genetic distances, marginal marker reversal and orientation uncertainty. It also reconciles shared orientation and slippage across siblings at each repeat using flanking evidence. Its chromosome trajectories treat siblings independently. This approximation preserves most mutation accuracy but loses inheritance and breakpoint accuracy. Every numerical control passes the format gates. No frontier model trial was run.

|Regime|Main perturbation|Reference inheritance|Reference crossover|Strong inheritance|Strong crossover|Strong failed per-regime gates|
|---:|---|---:|---:|---:|---:|---|
"""
names=['Variable coverage','Sparse markers','Marker reversals','Weak parental phase','Repeat stutter','Allelic dropout','Sparse orthogonal assay','Shared slippage','Extended genetic gaps','Similar parental lengths','Combined error','Sparse, closely spaced alleles and high error']
for r,(name,o,s,errors) in enumerate(zip(names,oracle,rows(strong),f)):
    report+=f'|{r}|{name}|{o[0]:.8f}|{o[1]:.8f}|{s[0]:.8f}|{s[1]:.8f}|{", ".join(axes[i] for i in errors) or "None"}|\n'
report+="""
## Execution evidence

The dev image was built offline with the authorized ARM64 base. The image runs as root with no GPU or extra packages. The verifier uses a separate unprivileged child for submitted code. See build.log and image-files.log. The private run.sh accepts a control directory name or oracle1 or oracle2. Each run uses a fresh auto-removed container, two CPUs, a 3 GiB memory plus swap cap and disabled networking. Logs include the cgroup memory peak and complete per-regime values. Timing is diagnostic only.

|Run|Verifier seconds|Container peak bytes|600 s / measured time|Reward|
|---|---:|---:|---:|---:|
"""
for k in runs[2:]:
    elapsed=float(extract(log(k),'elapsed'))
    peak=int(extract(log(k),'peak_bytes'))
    assert peak<3*2**30 and elapsed<120
    report+=f'|{k}|{elapsed:.3f}|{peak:,}|{600/elapsed:.1f}×|{extract(log(k),"reward")}|\n'
report+=f"""
Harbor 0.28.0 also completed a fresh local oracle trial with reward 1.0 and zero exceptions in jobs/verify-local. Its verifier took {float(extract(harbor,'elapsed')):.3f} seconds. The two Docker runs and Harbor produced this same SHA-256 digest of every prediction in order.

`{digest}`

The full task scan and public hashes are recorded in PUBLIC-HANDOFF.md. The final dev image contains exactly the six workspace files listed in image-files.log. The Dockerfile, instructions and task metadata complete the nine public files.
"""
Path('A-REPORT.md').write_text(report)
state=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['Sibling inheritance vectors and meiotic crossover localization','Diploid tandem-repeat assignment with coupled assay errors','Signed de novo event phasing with descendant transmission','Callable haplotype mutation rate estimation by motif size'],wrong_controls_failed=4,strong_baseline_failed_regimes=nfail)
Path('A-STATUS.json').write_text(json.dumps(state,indent=2)+'\n')
