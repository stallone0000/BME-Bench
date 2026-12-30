from pathlib import Path
import json,re,statistics

seed=json.loads(Path('seed_spec.json').read_text())
caps=[.139,.161,2.50,.55,.217]
worst=[.147,.282,3.55,.745,.303]
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
names=['Dosage RMS','Singlet NLL','Doublet NLL','Pair miss fraction','False doublet RMS']
def read(name):
    lines=Path('results',name+'.log').read_text().splitlines()
    rows=[line.split() for line in lines if re.match(r'^\d\d ',line)]
    assert [int(r[0]) for r in rows]==list(range(12))
    values=[list(map(float,r[1:-1])) for r in rows]
    means=list(map(float,lines[-5].split()[1:]))
    assert all(abs(statistics.mean(r[i] for r in values)-v)<2e-8 for i,v in enumerate(means))
    passed=all(m<=c for m,c in zip(means,caps)) and all(r[-1]=='pass' for r in rows)
    assert float(lines[-3])==int(passed)==int(name not in controls)
    return values,means,float(lines[-3]),int(lines[-2].split('=')[1]),int(lines[-1].split('=')[1])
trials=['dev1','dev2','stress1','stress2']
allruns={name:read(name) for name in trials+controls}
assert allruns['dev1'][:3]==allruns['dev2'][:3] and allruns['stress1'][:3]==allruns['stress2'][:3]
out=[]
def line(s=''):
    out.append(s)
line('''# Role A verification record

## Scope and integration

This is a CPU-only, two-capture genotype demultiplexing benchmark. It starts at paired allele count matrices. The assays include 16–32 diploid donors, sparse expression, unequal donor loads, shared inherited alleles, locus-dependent allelic bias, ambient mixing and sequencing error. The 12 experiments cross discovery doublet loads of 0, 5 and 10 percent with overlapping cell types, low-abundance donors, coverage changes and different degrees of relatedness. An enriched independent readout draws 3,200 droplets per experiment with two possible mixture orientations and locus-level repeat events. This is an engineering phantom. It provides no clinical validation.

The solver extends two components of the trimmed engine. The vectorized cell packing in cluster.py retains the original REF convention. The Rust projection is indispensable. The verifier hashes bridge.py and engine.rs, recompiles the latter from source, runs it on submitted profiles, cell weights and locks, then scores its actual discovery labels. Only its weighted counts are passed to consensus.py alongside calibration and readout observations. Neither a separate executable nor a submitted label vector can replace this step. A direct comparison with the pinned source matched the entire 116-line Rust prefix after removing comments and trailing spaces. Detailed extraction ranges and the paper-to-code gaps are in PROVENANCE.md.

The reference finds ten times the requested number of groups in a normalized sparse allele affinity embedding and merges groups using aggregated depth-weighted deviations. It tests excess within-group residual variation against diploid evidence and moves redundant centers to split merged populations while preserving reliable centers. Singlet versus mixture evidence downweights discovery doublets. The compiled likelihood, annealed harmonic weighting and locked updates produce the panel. The readout estimates diploid posteriors and integrates genotype uncertainty through the first four moments of the ALT probability. It retains both mixture orientations across all loci before combining them into an unordered pair. This is a new implementation of the missing initializer and an extension of the downstream evaluation.

## Executed checks

The private run and check.sh scripts build the prescribed tag, run with automatic removal, no network, two CPUs, 3 GiB RAM and no swap allowance above that limit. The base is the authorized ARM64 image. Build-time apt adds rustc. No package downloads occur at evaluation. The installed stack reported aarch64, rustc 1.75.0, NumPy 2.5.5 and SciPy 1.18.1. Each stage has a fresh working directory and filesystem restrictions via Linux Landlock. The grading script initially writes zero and only writes one after every check succeeds.

The dev seed is 1703. After development and a pilot calibration of the worst false-doublet cap from 0.296 to 0.303, the final independent seed 67330981 was run with frozen code and thresholds. The independent script changes just the seed in a private copy of the tests. Both pairs agree on all 12 rows and means to every reported digit. All controls used the final dev suite. Times include invocation of the installer and verifier, rounded to integer shell seconds. Peak bytes are the container memory.peak values. The verifier limit is 600 seconds.

| Run | Reward | Seconds | Peak bytes |
|---|---:|---:|---:|''')
for n,(rows,m,r,s,b) in allruns.items():
    assert b<=3*1024**3
    line(f'| {n} | {r:.1f} | {s} | {b} |')
slow=max(allruns[n][3] for n in trials)
assert slow<=120 and 4*slow<=600
line(f'''
The slowest oracle run had {600/slow:.1f}× timeout coverage. The starter and oracle both passed the interface smoke. The private sanity check independently verified a known nonidentity donor map, singlet and pair slicing, log scale, pair ties, false mass, count conservation, discovery ties, range checks, shape checks, lock quotas, NaN rejection and the probability simplex.

## Headroom

For a cap the percentage is 100 × (cap − value) / cap. For a floor it is 100 × (value − floor) / floor. A worst row uses the maximum error or minimum recovery across all 12 experiments for that axis. No rounding occurs before grading. The exact-shape, finite-value, lock-cardinality, probability-normalization, module-boundary and source-integrity checks are pass/fail gates. All passed on both runs of both suites.

| Axis | Limit | Dev | Margin | Independent | Margin |
|---|---:|---:|---:|---:|---:|''')
def display(name,c,values,sign=1):
    a,b=values
    x,y=[sign*(c-v)/c*100 for v in values]
    print(name,round(x,2),round(y,2))
    assert 15<=min(x,y)<=max(x,y)<=24
    line(f'| {name} | {c} | {a:.8f} | {x:.2f}% | {b:.8f} | {y:.2f}% |')
suites=[allruns[n] for n in ['dev1','stress1']]
for i,n in enumerate(names):
    display('Mean '+n,caps[i],[s[1][i] for s in suites])
    display('Worst '+n,worst[i],[max(r[i] for r in s[0]) for s in suites])
for i,n,c in [(5,'Minimum donor recall',.8),(6,'Minimum ARI',.835)]:
    display(n,c,[min(r[i] for r in s[0]) for s in suites],-1)
line('''
## Controls

The untouched workspace and a separate five-start analysis placed outside both registered modules exercise the integration gate. The standalone program also runs a small independent droplet analysis. The static control uses Ward groups, fixed pseudocounts and equal-share pair likelihood. The strong control uses normalized allele affinities, spectral coordinates, one Ward and four seeded k-means++ starts, eight annealed likelihood iterations per start, best marginal likelihood selection, full discovery pair search, adaptive reliability and locks, diploid posterior dosage, ambient correction, both contributor orientations and burst-aware likelihood for every pair. It uses posterior mean emission profiles and has no adaptive split repair. Each control completed all panels.

| Control | Reward | Failed panels | Dosage | Singlet | Doublet | Pair | False mass |
|---|---:|---:|---:|---:|---:|---:|---:|''')
def misses(r):
    return [n for n,v,c in zip(names,r,worst) if v>c]+(['recall'] if r[5]<.8 else [])+(['ARI'] if r[6]<.835 else [])
for name in controls:
    rows,m,r,_,_=allruns[name]
    failed=sum(bool(misses(row)) for row in rows)
    line(f'| {name} | {r:.1f} | {failed}/12 | '+ ' | '.join(f'{v:.8f}' for v in m)+' |')
line('''
### Strong control by panel

| Panel | Failed local checks |
|---|---|''')
for i,row in enumerate(rows):
    line(f'| {i:02d} | '+(', '.join(misses(row)) or 'pass')+' |')
multi=sum(sum(v>c for v,c in zip(row,worst))>=2 for row in rows)
assert multi>=4 and sum(v>c for v,c in zip(m,caps))>=2
line(f'''
The strong control missed at least two continuous error caps in {multi} experiments even excluding the recall and ARI floors. In total {failed} panels failed. Per-panel values for every system are in results/*.log in the column order above, followed by minimum donor recall, ARI and the panel decision. The control is an empirical difficulty check. No frontier-agent trial was conducted.

## Contract and handoff

The public contract pins row order, locus orientation, missingness, counts, read fractions, calibration, float casts, donor matching, class ordering, tie resolution, normalization tolerance, RMS aggregation, log clipping and all inequalities. There is no causal window or spatial boundary. Only one tiny interface example is public. The anonymous working license points to the complete MIT attribution retained with the private benchmark. Keep UPSTREAM-LICENSE with the code on distribution. The hash manifest covers all public files. Verification used Docker directly with the Harbor layout.
''')
Path('A-REPORT.md').write_text('\n'.join(out).replace('116-line Rust prefix','Rust operator prefix'))
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['Sparse diploid allele demultiplexing','Overcluster merging and selective repair','Annealed likelihood and locked profile updates','Ambient-aware genotype consensus and donor-pair posterior transfer'],wrong_controls_failed=4,strong_baseline_failed_regimes=failed,strong_baseline_multi_axis_regimes=multi)
Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
