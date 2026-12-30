from test_metrics import *
import os
def read(name):
    lines=pathlib.Path('final',name+'.log').read_text().splitlines()
    d=json.loads(lines[0])
    assert int(lines[1])==d['reward']
    d['elapsed']=int(lines[2].split('=')[1])
    d['peak']=int(lines[3])
    assert d['peak']<3*(1<<30) and d['elapsed']<=120
    return d
def cells(v,fmt='.6f'):
    return ' | '.join(format(x,fmt) for x in v)
def margin(row,bounds):
    return [100*(1-x/y) for x,y in zip(row,bounds)]
def grid(data):
    return [margin(row,b) for row,b in zip(data['regimes'],LIMITS)]
names=['dev1','dev2','validation1','validation2']
runs=list(map(read,names))
for i in range(0,len(runs),2):
    for key in ['regimes','pooled','failed']:
        assert runs[i][key]==runs[i+1][key]
    assert runs[i]['reward']==runs[i+1]['reward']==1
    assert all(15<=x<=24 for x in margin(runs[i]['pooled'],POOL))
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
bad=list(map(read,controls))
assert all(r['reward']==0 for r in bad)
strong=bad[-1]
assert strong['regimes']==json.loads(open('strong_final.log').readline())['regimes']
failed=sum(len(v)>=2 for v in strong['failed'][:-1])
assert failed>=4 and len(strong['failed'][-1])>=2
seed=json.load(open('seed_spec.json'))
with open('A-REPORT.md','w') as f:
    def out(*a):print(*a,file=f)
    out('''# Role A engineering and validation report

## Kernel and evidence flow

The unit is a masked, localized long-read family block. The simulation emits noisy nucleotide strings for insertion, deletion, tandem copy and inversion branches, with one to three linked tiles per molecule. Masked sequence is omitted. A labeled graph receives candidate sequences and every retained read tile. A call must produce parental chromosome paths with intact inheritance and calibrated genotype and phase probabilities. Resolving uncertainty in the two parental transmissions affects both children at all sites. Early dosage calls can discard linkage information needed to identify which chromosome a second child inherited.

The environment contains the pinned repository's MIT-licensed graph assembly library. Its scalar alignment source is byte-identical and its entire original graph implementation precedes the extension marker. The new driver runs AlignmentEngine::Align, Graph::AddAlignment and TopologicalSort before calling Graph::Evidence on each graph. The oracle obtains the graph multiple alignment and follows its sequence labels to recover the retained DNA. Only two normalized numbers per measurement cross into Graph::Resolve. Existing alignment ties do not change those recovered strings. The verifier hashes the driver, build, headers, immutable translation units and graph prefix and rebuilds. A preinstalled independent caller is overwritten. See PROVENANCE.md for the pinned files and paper mapping.

The reference sums the possible single-gap placements and substitution emissions, accounting for missing flanks and allele aliasing. It evaluates the coupled diploid likelihood for each intact sibling transmission pattern. A scaled second-order forward pass integrates over four parental bits per site. A fixed RNG draws 1,024 posterior paths by backward sampling. Joint draws estimate dosage and conditional cis probabilities. Iterative whole-chromosome orientation and constrained minimum-risk projection trade genotype errors against haplotype Hamming loss. Full path enumeration at 14 sites would require 4 × 16^14 joint hypotheses. The small exhaustive audit in check-dp checks all 4 × 8^4 assignments at three sites, including incomplete bridges and split molecules. Maximum absolute difference in log evidence was 5.33e−15.

This is a kernel task on generated local sequences. It does not evaluate whole-genome discovery, read mapping or real patient performance. The supplied paper uses pedigree concordance in evaluation. The task also uses family structure during inference.

## Regimes

Each regime draws independent templates, founder paths, transmissions, reads, molecule disruptions, strand-normalized endpoint truncation, alias and base errors. Sampling weights and affected sites vary between individuals and blocks.

| ID | Dominant conditions |
|---|---|
| 1 | Balanced coverage with mixed alleles |
| 2 | Sparse coverage and short links |
| 3 | Both parents undercovered |
| 4 | Parent-heavy sampling with repeat ambiguity and disrupted links |
| 5 | Repeat-rich, extensive clipping and allele aliasing |
| 6 | High molecule disruption and many three-site links |
| 7 | Short-span sampling and patchy site loss |
| 8 | High local gap and substitution rates, clipped ends |
| 9 | Lower alternate frequency with long noisy bridges |
| 10 | Strong local coverage dropout and clipping |
| 11 | Repeat-rich parental dropout and disrupted molecules |
| 12 | Sparse second child, heterogeneous depth |

## Mechanical checks

The published suite has 800 blocks per regime and seed 218164. A first calibration using this suite alone showed excessive variance in conditional phase margins when tested on other seeds. The final group limits use four calibration suites (218164, 87199301, 157039283 and 474031211, with 800, 800, 800 and 1,600 blocks per regime). For each loss we took the smaller of the four-suite arithmetic mean divided by 0.805 and the development value divided by 0.762, rounded to four decimals. The four pooled thresholds did not change. Only the limits changed during this calibration. All four calibration suites pass under the final limits. On replay of the archived losses, two individual calibration margins outside development fell outside 15–24% (24.27% and 14.08% for Cis). These pilot sets are excluded from independent validation.

After freezing the limits we used seed 801275413 with 1,450 blocks per regime (17,400 independent blocks) as a fresh stress suite. Only the generator seed and count are replaced in a temporary verifier copy by verifyfresh. Each pair of clean Docker runs had identical scores for every group and axis. All final logs are under final/. The dev and stress runs and all controls use the final build and thresholds.

Build used the requested ARM64 base and development tag with networking disabled. The private run script uses two CPUs, a 2,900 MiB cgroup limit, no GPU, all four requested two-thread variables and automatic removal. Times include solution installation where applicable, compilation, generation, inference and scoring. Peak is cgroup memory.peak over the entire container including file cache. These are direct Docker checks using the Harbor entry points.

| Run | GErr | GBrier | Path | Cis | Reward | Seconds | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|''')
    for label,r in zip(names+controls,runs+bad):
        out(f"| {label} | {cells(r['pooled'])} | {r['reward']:.1f} | {r['elapsed']} | {r['peak']/2**20:.1f} |")
    out()
    out(f"The 600 s verifier budget is {600/max(d['elapsed'] for d in runs):.2f} times the slowest reference run including the expanded stress set.")
    out('''
## Headroom

All losses are minimized. Percent headroom is 100 × (limit − loss) / limit. Pooled limits in column order are 0.170, 0.234, 0.114 and 0.112. Group thresholds are in the public contract. All 48 group checks and all four pooled checks must pass together. Raw full-precision values are in the corresponding log files.

| Dataset and group | GErr % | GBrier % | Path % | Cis % |
|---|---:|---:|---:|---:|''')
    for label,r in zip(['Dev','Stress'],runs[::2]):
        out(f"| {label} pooled | {cells(margin(r['pooled'],POOL),'.2f')} |")
        for j,row in enumerate(grid(r),1):
            out(f"| {label} {j} | {cells(row,'.2f')} |")
    out()
    for label,r in zip(['Dev','Stress'],runs[::2]):
        vals=[v for row in grid(r) for v in row]
        out(f"{label} group margins span {min(vals):.2f}% to {max(vals):.2f}%. {sum(15<=v<=24 for v in vals)} of 48 lie in the target band.")
    out('''
All four pooled axes and every individual GErr, GBrier and Path check have 15–24% headroom in both suites. All 48 individual dev checks meet that band. In the independent suite two Cis checks exceed the target slightly (group 7 at 24.06% and group 9 at 25.21%). No limit has less than 15% or more than 28% headroom. Conditional Cis uses only pairs of true heterozygotes and has higher between-seed variance. The final limits were kept fixed after the fresh test. Discrete checks require valid dimensions, finite probabilities, probability sums within tolerance, diploid binary paths and intact inheritance in every block. All reference runs had zero violations. No percentage slack applies to those checks. test_metrics.py separately checked malformed outputs, global swaps, phase changes and exact threshold agreement with the contract.

## Discrimination

The untouched starter emits reference paths and uninformative probabilities. The bypass installs and smoke-tests a separate allele-distance caller without extending the engine. The rebuild restores the starter, producing the same score. The static control uses full sequence emission likelihoods and joint Mendelian single-site inference over all sibling transmissions, followed by minimum expected dosage loss. The strong control adds read-backed phasing conditional on these calls. It uses the same clipped DNA emissions, full three-site split-aware molecule factors and exact forward integrals as the oracle, then posterior draws, chromosome medoid selection and tempered conditional phase probabilities. Its limitation is the irreversible separation of dosage inference from linkage. All four controls compile and pass schema checks.

| Control | Failed pooled axes | Groups with ≥1 failure | Groups with ≥2 failures | Reward |
|---|---|---:|---:|---:|''')
    def axes(v): return ', '.join(['GErr','GBrier','Path','Cis'][i] for i in v) or 'none'
    for label,r in zip(controls,bad):
        out(f"| {label} | {axes(r['failed'][-1])} | {sum(bool(v) for v in r['failed'][:-1])} | {sum(len(v)>=2 for v in r['failed'][:-1])} | 0.0 |")
    out('''
| Strong group | GErr | GBrier | Path | Cis | Failed |
|---|---:|---:|---:|---:|---|''')
    for j,row in enumerate(strong['regimes']):
        out(f"| {j+1} | {cells(row)} | {axes(strong['failed'][j])} |")
    out('''
The status counts groups failing at least two axes. No live frontier-model trial was conducted. These controls provide measured discrimination against the specified implementations only. No B or C report existed at intake.
''')
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain='T05_CSB',stack='compbio-gpu',gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['partial-order DNA alignment and graph threading','clipped breakpoint allele evidence','joint diploid genotyping and intact family transmission','whole-block phasing and conditional cis probability'],wrong_controls_failed=4,strong_baseline_failed_regimes=failed)
pathlib.Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
