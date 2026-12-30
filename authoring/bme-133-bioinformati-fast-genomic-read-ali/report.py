import json
from pathlib import Path
import statistics
from io import StringIO
import re
base=Path(__file__).resolve().parent
out=StringIO()
def p(*a): print(*a,file=out)
pool=[.098,.0435,11.7,10]
limit=[.114,.052,13.1,11.0]
def get(name):
    lines=(base/f"logs/{name}.log").read_text().splitlines()
    def line(tag):
        return next(l.split()[1:] for l in lines if l.startswith(tag+' '))
    result=dict(reward=float(line('reward')[0]),seconds=float(line('verifier')[1]),peak=int(line('peak')[0]))
    if name in ('nop','standalone_bypass'):
        assert any("Rejected unimplemented" in s for s in lines)
        return result
    result['seed']=next(s for s in lines if s.startswith('SEED'))
    result['digest']=line("output")[1]
    raw=[list(map(float,l.split()[1:])) for l in lines if re.match(r'^panel\d\d ',l)]
    assert len(raw)==12 and all(r[4]==960 for r in raw)
    result.update(pooled=list(map(float,line('pooled'))),worst=list(map(float,line('maxima'))),
                  regimes=[r[:4] for r in raw],supported=sum(int(r[5]) for r in raw))
    for stats,fn in (('pooled',statistics.mean),('worst',max)):
        assert all(abs(fn(col)-v)<1e-9 for col,v in zip(zip(*result['regimes']),result[stats]))
    return result

runs=[('Dev','dev4','dev5'),('Stress','holdout3','holdout4'),('Blind','unseen3','unseen4')]
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
data={k:get(k) for k in controls+[s for _,x,y in runs for s in (x,y)]}
for name,x,y in runs:
    u,v=data[x],data[y]
    for tag in ('digest','seed','pooled','worst','regimes','supported'): assert u[tag]==v[tag]
    for d in (u,v): assert d['reward']==1 and d['seconds']<=120
for k in controls: assert data[k]['reward']==0
assert max(r['peak'] for r in data.values())<=3*1024**3
def failed(x): return sum(a>b+1e-10 for a,b in zip(x,limit))
strong=data[controls[-1]]
joint_fail=[i for i,x in enumerate(strong['regimes']) if x[0]>limit[0] and x[1]>limit[1]]
assert len(joint_fail)>=4
p('''# Private Role A report

## Scope and grounding

The task is a CPU paired-read alignment extension for synthetic homologous capture fragments. Each suite has 480 panels and 11,520 read pairs. The assigned ARM64 image builds C and C++17 offline without extra packages. There are no patients, pretrained weights, stochastic training steps or diagnostic claims. PROVENANCE.md records the citation, tree pin and source-level mapping. No repair reports were present at intake.

The driver orients reads and windows and invokes both editable modules. The original packed BWT, double-strand rank/extension, queued two-pass interval search, batched sampled suffix lookup and insert score execute on the data path. The capture adapter filters projected matches at true boundaries and checks the original directional bases. Either end can supply support. All denominators and reported paths are restricted to those loci. Known fragment endpoints replace general whole-genome chaining and free-end search. This tests a targeted downstream use of the paper's mechanisms. It does not reproduce genome-scale throughput or measure variant calling.

The verifier hashes frozen source and module prefixes, requires both implementations to change, ignores candidate binaries, and links a fixed driver. Submitted code runs in a separate process under a static build, 1 GiB address-space bound and empty filesystem except for the executable. The audit program is compiled separately from the frozen code only. It reconstructs eligible loci, validates coordinates, gap runs, diagonal limits, path uniqueness and list sizes, and recomputes a forward sum over every legal extension. It scores marginal rows with all legal partners. Solver scratch weights never enter grading. An auxiliary exhaustive check in validate.sh compared 21,340 small paths over 72 length pairs under both states, including peak recovery, total scores and individual weights. Eight malformed paths were rejected.

## Design and discrimination

The model couples oriented conversion, Phred noise, two gap length scales, insert probability, competing loci and a molecule-wide latent library state. Each export slot must buy joint probability or new mate coverage while reusing rows. J and M are probability losses. A counts paired evaluations and U counts distinct mate records. These are downstream work proxies, independent of machine speed. The reference uses reverse suffix sums and bounds, enumerates promising paths separately under both states and rescores their union. It selects edges using incremental joint and marginal mass with separate prices for an edge and a new row. It promises no global optimum.

The hidden epochs vary GC composition, copy count and divergence, tandem repeats, strand conversion, end dropout, near-native chemistry, stutter insertions, insert dispersion, long gaps, inverted copies and cycle bursts. Every regime includes changes of library during the stream. Each suite uses two deterministic random streams per regime. Development and stress populations were used to examine variance. The original blind check exposed excess headroom in one worst-case loss. The final design pairs end dropout and stutter in reciprocal runs and tightens the worst joint loss cap from 0.125 to 0.114. The crossover keeps every panel, preserves the pooled distribution and leaves the solver unchanged. An additional unseen suite checked this revision. After measuring the independent outputs, only the ceiling constants were tightened to cover all populations with 15–24% margin. The reference and all populations remained fixed during this last calibration. Each row below was obtained by running solve.sh in two clean containers. Digest equality covers the ordered output bytes of all regimes.
''')
p('|Suite|Seeds|Supported loci|Time in s, two runs|Peak MiB, two runs|Rewards|')
p('|---|---|---:|---:|---:|---|')
for title,x,y in runs:
    u,v=data[x],data[y]
    p(f"|{title}|{u['seed'][7:]}|{u['supported']}|{u['seconds']:.3f}, {v['seconds']:.3f}|{u['peak']/2**20:.2f}, {v['peak']/2**20:.2f}|1.0, 1.0|")
longest=max(data[k]['seconds'] for _,x,y in runs for k in (x,y))
p(f"\nThe 600 s verifier allowance is {600/longest:.2f}× the slowest oracle run. Each container used two CPUs, no GPU, no network and a 3 GiB cgroup limit. The cgroup peaks cover builds as well as execution. Earlier serial calibration exceeded the runtime goal on a busy host. The final verifier runs two independent regimes concurrently and the oracle prunes low-weight path alternatives earlier.\n")
for title,x,y in runs:
    p(f"- {title} ({x} and {y}) shared output digest `{data[x]['digest']}`.")
p('''
## Quantitative locks

Each cell gives the measured cost followed by 100 × (ceiling − cost) / ceiling. Worst means the largest of twelve regime means, independently per column. All hard checks are binary, with 1–64 distinct valid picks required for each input pair and no invalid paths allowed. Both repetitions in each suite passed these invariants.

|Lock|Axis|Ceiling|Dev|Stress|Blind|
|---|---|---:|---:|---:|---:|''')
for lock,ceils in (('pooled',pool),('worst',limit)):
    for i,c in enumerate(ceils):
        vals=[data[x][lock][i] for _,x,y in runs]
        margins=[100*(1-v/c) for v in vals]
        p(f"|{lock}|{'JMAU'[i]}|{c}|"+'|'.join(f'{v:.7f} ({m:.2f}%)' for v,m in zip(vals,margins))+'|')
        assert all(15<=m<=24 for m in margins), margins
        print(lock,'JMAU'[i],margins)
p('''
## Mechanical controls

|Control|J|M|A|U|Regimes over both loss ceilings|Reward|
|---|---:|---:|---:|---:|---:|---:|''')
for name in controls:
    d=data[name]
    if 'pooled' not in d: p(f'|{name}|source gate|—|—|—|—|0.0|')
    else:
        count=sum(x[0]>limit[0] and x[1]>limit[1] for x in d['regimes'])
        p(f'|{name}|'+ '|'.join(f'{v:.8f}' for v in d['pooled'])+f'|{count}/12|0.0|')
p('''
The untouched source builds and passes the format-only smoke. The standalone control builds a separate full-panel edit aligner and emits a valid smoke placement. Both fail the required upstream edits. The static control uses the best paths of each individual state and chooses one placement with independent mate mixtures. The strong control uses the full model, suffix mass and up to 48 paths per state per end with a more permissive search cutoff than the oracle. It ranks joint hypotheses with credit for new marginal mass, up to 11 pairs and 10 rows per input, stopping if the gain is negligible. This classical fixed allocation fits both work ceilings. It cannot shift enough budget from simple reads to highly ambiguous molecules. No intentionally corrupted numerics or malformed outputs are involved.
''')
p('Both losses exceeded the actual per-regime bounds in regimes '+', '.join(f'{i:02}' for i in joint_fail)+'.\n')
p('|Regime|Dev J|Dev M|Dev A|Dev U|Strong J|Strong M|Strong A|Strong U|')
p('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
for i,row in enumerate(data['dev4']['regimes']):
    p(f'|{i:02}|'+ '|'.join(f'{v:.6f}' for v in row+strong['regimes'][i])+'|')
p('''
## Reproduction

Run run.sh with build followed by nop, standalone_bypass, decoupled_or_static, strong_competent_baseline, dev4, dev5, holdout3, holdout4, unseen3 and unseen4. Each docker run uses --rm. Only the two seed constants in a temporary verifier copy change for stress or blind tests. The default task always uses the dev suite. See logs for individual measurements and PUBLIC-HANDOFF.md for the manifest. The temporary dev image is removed at handoff. These empirical controls measure discrimination against the specified implementations. No frontier model trial is claimed.''')
(base/'A-REPORT.md').write_text(out.getvalue())
seed=json.loads((base/'seed_spec.json').read_text())
status=dict(status='ready_for_b',task_id=base.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['batched bidirectional BWT interval search','sampled suffix array coordinate recovery','strand-aware paired capture alignment','quality-dependent dual-affine path weighting','shared-state paired hypothesis export'],wrong_controls_failed=4,strong_baseline_failed_regimes=len(joint_fail))
if __import__('sys').argv[1:]==['publish']:
    (base/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
