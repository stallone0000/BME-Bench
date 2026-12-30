from pathlib import Path
import json,re
d=Path(__file__).resolve().parent
a=d.parent
seed=json.loads((a/'seed_spec.json').read_text())
controls=['nop','standalone-bypass','naive','strong-competent-baseline','greedy','adaptive','budgeted','conservative','joint','tv']
oracles=['dev1','dev2','unseen1','unseen2']
def raw(k,f):
    return (d/'release'/k/f).read_text()
def results(k):
    return json.loads(raw(k,'results.json'))
def reward(k):
    return raw(k,'reward.txt').strip()
def metrics(k):
    return [c for c in results(k)['cases'] if 'value' in c]
def secs(k):
    t=re.search(r'real\s+(\d+)m([\d.]+)s',raw(k,'log'))
    return int(t[1])*60+float(t[2])
def mem(k):
    return max(map(int,re.findall(r'^([0-9]+)$',raw(k,'log'),re.M)))
axes='JMAUTV'
def violations(k):
    caps={c['name'][-1]:c['limit'] for c in metrics('dev1') if c['name'].startswith('worst')}
    return {c['name']:''.join(j for j in axes if c['metrics'][j]>caps[j]+1e-10)
            for c in results(k)['cases'] if 'metrics' in c}
def margin(m):
    return 100*(1-m['value']/m['limit'])
for k in oracles:
    assert reward(k)=='1.0' and results(k)['counts']['pass']==25
    for m in metrics(k):
        print(k,m['name'],margin(m))
        assert 15<=margin(m)<=24
    assert secs(k)<=120
for k in controls:
    assert reward(k)=='0.0'
    if metrics(k):
        assert [m['limit'] for m in metrics(k)]==[m['limit'] for m in metrics('dev1')]
        assert results(k)['counts']['pass']>=13
for k in ['dev','unseen']:
    assert raw(k+'1','results.json')==raw(k+'2','results.json')
strong='strong-competent-baseline'
n=sum(len(v)>=2 for v in violations(strong).values())
assert n>=4
peak=max(mem(k) for k in oracles+controls)
assert peak<=3*1024**3
lines=[]
out=lines.append
out("""# Role A repair of paired alignment export

## Why the objective changed

The prior single-price policy stayed within 1.109 times every original oracle cost on the older calibration. The 93% policy, fixed greedy and archived adaptive policy passed the independent review. Retaining mass alone permits systematically overrepresenting one homolog or a small set of alternative gap placements. A downstream consumer that renormalizes the list sees this as biased evidence. The new T and V costs measure that change directly at the locus and mate levels. A and U still meter the actual paired records and materialized rows. J and M measure omitted support before conditioning. Every submitted list is checked independently of its order.

## Execution and reference

The CPU-only C/C++ mapper builds a packed index from oriented capture DNA, performs the original queued two-pass interval search and sampled suffix recovery, checks unconverted bases and uses upstream orientation and insert scores. Both extension points are compiled below frozen upstream units. The fixed driver constructs all admissible windows and resolves returned indices. The scorer independently reconstructs eligibility and computes forward partitions over all legal paths. All inputs are synthetic. See PROVENANCE.md for exact source correspondence.

The reference computes backward partitions and suffix maxima in both states, enumerates competitive paths, merges duplicate strings and rescores in both states. It builds nested lists per locus using joint mass and endpoint deficits. It considers common fractions of the full conditional mass across homologs and evaluates the resulting lists with their global normalizers, row reuse and both distortion costs. The extra cost for locus distortion exceeding 0.01 discourages large individual shifts. The search is approximate and uses no knowledge of the generator, future pairs or regime identity. No claim of global optimality is required.

The verifier uses the sum of positive probability excesses to compute total variation. Missing keys have zero exported support. A separate exhaustive test in tv/projection.cpp enumerates all legal pairs on two small loci with two shared states and compares the direct half-L1 calculation and all other metrics against the actual scorer, including a reused row. All six agree within 1e-12. See tv/unit.log for the comparison and public smoke result.

## Frozen Docker verification
""")
out(f"Each suite has 12 processes of 40 panels × 24 pairs. The development base seed is 347817. The independent seed {(d/'release'/'unseen').read_text().strip()} was drawn after freezing the task. Only the base seed changes. Each regime mixes dispersed gaps, repeat-centered gaps and a boundary substitution in a homolog. tv/profile.sh checks the length and duplicate-window profile. Public fractions define workload coverage. Exact families and seeds stay private.\n")
out('| Run | Checks | Reward | Verifier seconds | Peak MiB |')
out('|---|---:|---:|---:|---:|')
for k in oracles:
    out(f'| {k} | 25/25 | 1.0 | {secs(k):.3f} | {mem(k)/2**20:.2f} |')
out(f"""
The two results.json files per suite match byte for byte. Minimum verifier timeout ratio is {600/max(map(secs,oracles)):.2f}×. The largest memory.peak across reference and control runs was {peak} bytes. Runs used Docker on ARM64 with two CPUs, 3 GiB, zero GPU slots, no network and automatic removal. Times cover tests/test.sh including compilation. The solver installation is separate.

Reserve is 100 × (1 − cost / ceiling). Worst means the largest regime average for each column independently.

| Axis | Ceiling | Dev | Reserve | Unseen | Reserve |
|---|---:|---:|---:|---:|---:|""")
for x,y in zip(metrics('dev1'),metrics('unseen1')):
    out(f"| {x['name']} | {x['limit']} | {x['value']:.10f} | {margin(x):.3f}% | {y['value']:.10f} | {margin(y):.3f}% |")
out("""
Discrete requirements are exact. Each run validated 11,520 lists of 1–64 unique triples, eligible loci, legal endpoints, complete consumption, band width, gap adjacency, framing and frozen units. No slack applies to validity. The 25 checks cover the build, twelve complete streams and twelve numeric bounds.

## Controls

The exact review policies reside under a-controls/frozen. The static control selects the central gap at the first hit. The standalone driver runs separately on the smoke input and fails immutable-source checks. The strong control uses full two-state partitions, best-first path search up to 24 per state, deduplication and joint rescoring, stopping at 93% or 18 picks. Greedy caps pairs at nine and rows at eight. Adaptive is the unchanged archived winner. Budgeted and conservative lower its target to 9.35 and 8.25. Joint uses the 8.25 target and 0.035 marginal bonus. TV is a new control using the same path search, exact global distortion and work scoring of every single-edge addition, a damped locus penalty during construction and the best evaluated export along that trajectory. These variants share code.

| Control | Passed | Failed | Reward | Failed bounds or prerequisite | Regimes over ≥2 worst caps |
|---|---:|---:|---:|---|---:|""")
for k in controls:
    x=results(k)['counts']
    fails=', '.join(m['name'] for m in metrics(k) if not m['pass']) or ('fixed driver' if k=='standalone-bypass' else 'empty lists')
    count=sum(len(v)>=2 for v in violations(k).values()) if metrics(k) else '—'
    out(f"| {k} | {x['pass']} | {x['fail']} | {reward(k)} | {fails} | {count} |")
out("""
Regime diagnostics compare each regime mean with the six worst ceilings. A dash means all six meet the ceilings. The figures below are the strong control's values.

| Regime | J | M | A | U | T | V | Over |
|---|---:|---:|---:|---:|---:|---:|---|""")
for c in results(strong)['cases'][1:13]:
    out('| '+c['name']+' | '+' | '.join(f"{c['metrics'][j]:.7f}" for j in axes)+' | '+(violations(strong)[c['name']] or '—')+' |')
out(f"""
## Reproduction

From this authoring directory run `bash tv/replay.sh`, `bash tv/unit.sh` and `python3 tv/finish.py`. The first command builds bmebench-a-{a.name}:dev from the authorized base. Remove it afterward with `docker rmi -f bmebench-a-{a.name}:dev`. tv/release contains raw reward, timings and JSON for each named run. tv/runs holds the exploratory calibrations including the initial held-out check that passed but had insufficient reserve on worst M and V. After that check, the paralog block was extended to include recurring loss of one mate during insertions. The initial held-out seed then became a calibration seed. In a further calibration, the worst T ceiling tightened from 0.00232 to 0.00224 because the reserve exceeded 24% on seed 29477212. The second calibration on seed 82073659 showed 25.64% and 24.80% reserve on pooled M and V. Their ceilings tightened to 0.0496 and 0.0598. On seed 38749068 the old reference had only 14.12% reserve on worst T. The final reference adds a penalty for per-pair locus distortion above 0.01. The public constraints and verifier were frozen before this last reference change. The prior trials are calibration evidence only. tv/freeze.sha256 records the task before the held-out draw. PUBLIC-HANDOFF.md covers the anonymous public files. This is a Docker replay of the revised verifier. Independent Role B and native Harbor reruns remain separate reviews.
""")
(a/'A-REPORT.md').write_text('\n'.join(lines))
status=dict(status='ready_for_b',task_id=a.name,subdomain='T05_CSB',stack='compbio-gpu',gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['batched bidirectional interval search and sampled suffix lookup','directional conversion and insert scoring','shared-state paired gapped extension','distribution-preserving alignment export'],wrong_controls_failed=len(controls),strong_baseline_failed_regimes=n)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
