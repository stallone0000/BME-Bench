from pathlib import Path
import json,re,sys
import numpy as np
from grade import POOL,SINGLE
root=Path(__file__).resolve().parent
def read(name):
    lines=(root/(name+'.log')).read_text().splitlines()
    assert lines[-1] in ('0.0','1.0')
    rows=np.array([np.fromstring(row.split('[')[1][:-1],sep=' ') for row in lines if row.startswith('panel')])
    h=lines[-4].split()[-1] if len(rows) else '-'
    return rows, h, float(lines[-3].split()[1]), int(lines[-2])/2**20, lines[-1]

oracle=['dev1','dev2','fresh1','fresh2']
controls=['nop','standalone_bypass','external_driver','decoupled_or_static','strong_competent_baseline']
runs={name:read(name) for name in oracle+controls}
for i,k in enumerate(oracle):
    x,h,t,mem,r=runs[k]
    assert x.shape==(12,5) and r=='1.0' and t<120 and mem<3072
    assert h==runs[oracle[i^1]][1] and np.array_equal(x,runs[oracle[i^1]][0])
for k in controls:
    assert runs[k][-1]=='0.0'
axes=['Bridge','Linear','Circle','Phase','Dosage']
results=['''# Role A verification

## System and scope

The CPU task conditions on the repaired G1 genome of a single mother. It asks for joint inference from paired synthetic daughter assays on real autosomal reference coordinates. The assay, phase uncertainty and scoring rules are extensions. This is a computational genomics benchmark, with no patient or treatment claims.

The driver always constructs the upstream breakpoint and adjacency objects. The trimmed get_adjacency_ID, update_path_by_adj and set_path_type routines recover directed components, assign path IDs, track centromeres and identify end types. Lookup no longer changes orientation on an already visited edge of a one-interval circle, and the parallel-edge pointer is guarded. The adapted graph walk visits free telomeres first. The grader pins the two driver files and builds only the submitted genome.cpp with them. The solver consumes p.nodes, p.n_centromere, p.is_circle and the breakpoint path map to implement the genome extension. See PROVENANCE.md for the exact upstream mapping.

The generator constructs haplotype intervals, junctions, candidate ruptures and oriented segments independently of the C++ walker. It samples acentric partitioning, sister fusion and reciprocal bridge breakage, then integrates realized dosage over assay windows. A chromosome-wide contrast sign couples derivatives including translocations. The 12 regimes vary arm, fragmentation density, inversion and exchange opportunities, circle fraction, boundary dispersion, dropout and channel noise. Each uses 480 independent divisions. All samples have all three classes. The row simplex and fixed physical state supports enforce conservation even in partial bins. Scoring uses latent outcomes drawn before measurement. No solver output or reference score defines truth.

## Reference and checks

The oracle constructs a discrete log likelihood on path and chromosome variables. Squared assay residuals yield local terms, path interactions and phase interactions. It sums over eliminated variables in bounded intermediate tables and propagates separator probabilities back for every marginal. No Monte Carlo convergence criterion is used. This is exact for the supported suites, with an explicit three-million-entry intermediate work guard. Arbitrarily dense graphs beyond these panels could exceed that guard.

The independent dense enumerator in check_exact.py tested 50 small cases of 1,152 outcomes each. The maximum absolute probability error was 2.34e-15 or less. audit_cases.py and audit_graph.cpp checked partition boundaries, walk direction, edge alternation, centromeres, site eligibility and class counts on 1,080 divisions across three disjoint seed ranges. See validation.log. smoke.log records the public interface check. Harbor 0.28.0 parsed the CPU task, including the shared main verifier. Acceptance tests ran directly in offline ARM64 Docker with two CPUs and a 3 GiB memory and swap ceiling. No GPU, package downloads or external data were used.

Development base 8364910 and calibration base 41350961 informed the thresholds. The final independent base 73165039 was evaluated after freezing the gates. Each seed is base + 100000 times zero-based panel + zero-based case. The fresh mount changes only seed.py. Preliminary runs in pilot/ predate the orientation fix and final calibration. run.sh records the container options. Timing includes build, generation, candidate execution and scoring. Peak is the container cgroup high-water mark in MiB.

| Run | Reward | Seconds | Peak MiB | Output SHA-256 |
|---|---:|---:|---:|---|''']
for k in oracle:
    _,h,t,mem,r=runs[k]
    results.append(f'| {k} | {r} | {t:.3f} | {mem:.1f} | {h} |')
results.append(f'''
The slowest run leaves {600/max(runs[k][2] for k in oracle):.2f}× timeout coverage. In each run all 12 panels satisfied row counts, state order, finiteness, range and normalization. Hard discrete validity is binary and has no continuous margin.

## Continuous losses

Headroom is 100 × (ceiling − observed loss) / ceiling. Worst denotes the maximum across panel means separately for each axis. Each repeat gave byte-identical output.

| Lock | Metric | Ceiling | Development | Headroom | Fresh | Headroom |
|---|---|---:|---:|---:|---:|---:|''')
def pooled(k):
    line=next(x for x in (root/(k+'.log')).read_text().splitlines() if x.startswith('pooled'))
    return np.fromstring(line.split('[')[1].split(']')[0],sep=' ')

for lock,fn,limit in [('Pooled',np.mean,POOL),('Worst',np.max,SINGLE)]:
    for i,metric in enumerate(axes):
        vals=[pooled(k)[i] if lock=='Pooled' else fn(runs[k][0],axis=0)[i] for k in ('dev1','fresh1')]
        head=[100*(1-z/limit[i]) for z in vals]
        assert all(15<=z<=24 for z in head)
        results.append(f'| {lock} | {metric} | {limit[i]} | {vals[0]:.8f} | {head[0]:.2f}% | {vals[1]:.8f} | {head[1]:.2f}% |')

results.append('''
## Wrong controls

The external standalone executable parses the graph itself, runs inference and emits six well-formed smoke rows. The additional external driver uses the existing graph with a separate translation unit. Neither modifies the submitted module. The static estimator uses the correct priors, exact single-path observation model and integrated phase while fixing other paths at mean dosage. The full numerical baseline shares the oracle's physical likelihood and all interaction tables, then performs damped log-domain sum-product with reverse-message removal, up to 120 synchronous iterations and averaging of the last 20 iterates when unconverged. Its loops can overstate phase confidence and misallocate reciprocal changes. It is scored on probabilities with the same decoder and input domain.

| Control | Reward | Seconds | Failure | Panels over any ceiling | Panels over at least two |
|---|---:|---:|---|---:|---:|''')
for k in controls:
    x,h,t,mem,r=runs[k]
    if not len(x):
        results.append(f'| {k} | {r} | {t:.3f} | No rows from submitted module | — | — |')
        continue
    assert x.shape==(12,5)
    count=(x>SINGLE).sum(axis=1)
    failed=', '.join(a for a,b in zip(axes,x.mean(0)>POOL) if b)
    results.append(f'| {k} | {r} | {t:.3f} | Pooled {failed} | {(count>0).sum()} | {(count>=2).sum()} |')
strong=runs[controls[-1]][0]
nfail=int(((strong>SINGLE).sum(axis=1)>=2).sum())
assert nfail>=4 and (strong.mean(0)>POOL).sum()>=2
results.append('''
| Strong baseline | Bridge | Linear | Circle | Phase | Dosage | Failed axes |
|---|---:|---:|---:|---:|---:|---|''')
for k,x in list(enumerate(strong))+[('Pooled',pooled(controls[-1]))]:
    failures=', '.join(a for a,b in zip(axes,x>(POOL if k=='Pooled' else SINGLE)) if b)
    results.append(f'| {k} | '+' | '.join(f'{v:.8f}' for v in x)+' | '+(failures or 'None')+' |')
results.append('''
The strong failure count in A-STATUS.json counts only regimes failing at least two individual panel ceilings. Baselines measure discrimination. No blind frontier trial has been conducted by Role A.
''')
(root/'A-REPORT.md').write_text('\n'.join(results))
spec=json.loads((root/'seed_spec.json').read_text())
status={k:spec[k] for k in ('task_id','subdomain','stack','repo_url')}
status.update(status='ready_for_b',gpu_required=False,commit_sha=spec['head_sha'],
real_system_mechanisms=['oriented interval adjacency walks','sister fusion and dicentric rupture','acentric segregation','phase-uncertain paired haplotype dosage inference'],wrong_controls_failed=len(controls),strong_baseline_failed_regimes=nfail)
(root/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
