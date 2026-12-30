from pathlib import Path
from datetime import datetime
import json, re
d=Path(__file__).resolve().parent
seed=json.loads((d/'seed_spec.json').read_text())
v=d/'verified'
suites=['dev','fresh','blind','stress','unseen']
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','independent_baseline']
runs=[s+i for s in suites for i in '12']+controls+['linked_strong']
axes='LRBSW'
pool=[.110,.110,.220,.0535,.00605]
caps=[.112,.112,.224,.055,.00630]
def read(name):
    log=(v/(name+'.log')).read_text()
    def number(key):
        return float(re.search(key+r'=([0-9.]+)',log)[1])
    assert number('reward')==float(name not in controls and name!="linked_strong")
    assert number('peak')<=3*1024**3
    if name.startswith(('dev','fresh','linked_strong')):
        rows=[json.loads(x)['metrics'] for x in log.splitlines() if x.startswith('{')]
        assert 'All CUDA boundaries and joined answers verified' in log
        cases=[]
    else:
        data=json.loads((v/name/'results.json').read_text())
        cases=data['cases']
        assert cases[0]['pass'] and 'GB10' in cases[0]['device']
        assert data['counts']['total']==74
        assert sum(c['pass'] for c in cases if 'tolerance_fraction' in c)==(0 if name in controls[:2] else 60)
        assert (data['counts']['pass']==74)==(name not in controls)
        rows=[[f['metrics'][k]['value'] for k in axes] for f in data['families'].values()]
    assert len(rows)==13
    return rows,cases,number('elapsed_ns')/1e9,number('peak')/2**20
data={n:read(n) for n in runs}
job=(v/'job').read_text().strip()
trial=next((d.parents[1]/'synth/a-repair-jobs'/job).glob('*/verifier/results.json'))
native=json.loads(trial.read_text())
stats=json.loads((trial.parents[1]/'result.json').read_text())
assert stats['exception_info'] is None and stats['verifier_result']['rewards']['reward']==1
duration=(datetime.fromisoformat(stats['verifier']['finished_at'])-datetime.fromisoformat(stats['verifier']['started_at'])).total_seconds()
assert native['families']==json.loads((v/'blind1/results.json').read_text())['families']
assert native['cases'][1:]==data['blind1'][1][1:]
assert all(line=='512 256 256' for line in (v/'panel20.txt').read_text().splitlines()[-4:])
out=[]
p=out.append
p("""# Role A GPU repair

## Failure and fix

The previous objective charged for live endpoints and skew but missed warp idle work. On panel 20 its long cuts were 2, 511, 1 and 1. The repaired planner keeps the midpoint assignment in competition for every panel. It constructs prefix and suffix tries, searches connected sets of split edges, then compares complete assignments using distinct endpoint count, useful lengths, skew and actual descending groups of four on each side. A final one-base translation of each active component in either direction can improve packing without splitting a shared endpoint. Invalid shifts are discarded. There is no panel-size switch or seed lookup. All four 512-base candidates now split at 256 (verified/panel20.txt).

The original public limits and all five frozen verifier files are unchanged. The contract pins destination-index quality, virtual starts, seam insertion ownership, terminal states, padding, lane order, literal deduplication, stable ties, partial blocks, weighting and tolerances. No public changes were needed.

## Execution

The driver rebuilds the five fixed translation inputs with only three editable regions. The pinned upstream letter conversion, shared five-letter emissions, thread layout, register wavefront and shuffle reduction run on GB10. Forward mass and extension moments meet an adjoint suffix with insertion closure. The CUDA join combines first moments by the product rule and adds paths wholly on either side. Independent binary64 checks cover every boundary and unsplit pair. Synthetic sequencing panels provide computational evidence only.

Each suite has 12 regimes of five panels. Dev and fresh use the archived linked-allele generator with seeds 521047 and 74530921. Blind uses the frozen reviewer generator with base 981327. Stress uses 24831029 and exposed a packing issue during development. Unseen uses 71029831 first run after the final change. These three cover recombinant panels, lane and length edges, ambiguity, repeats, mismatch, quality extremes, gap biases and junctions. Each pair of repeats agrees on every budget and all recorded numerical errors.

Run check.sh with the names below after building the prescribed dev tag. Each run uses a fresh offline Docker container, two CPUs, all GPUs, a 3 GiB cgroup and automatic removal. Raw logs are in verified/. The explicit CUDA buffers occupy under 16 MiB even with no reuse (two sets of 8 × 160 × 6160 bytes plus inputs, maps and answers). GB10 unified memory does not expose an independent VRAM high-water mark here.
""")
worst=max([duration]+[data[n][2] for n in runs if n not in controls and n!='linked_strong'])
assert worst<=120
p(f"Harbor 0.28.0 trial {trial.parents[1].name} scored 1.0 with no exception in {duration:.3f} s of verification. All 74 checks match blind1. The slowest oracle leaves {600/worst:.2f}× under the verifier timeout.\n")
p('| Run | CUDA | Numerical panels | Budgets including pool | Reward | Seconds | Peak MiB |\n|---|---|---:|---:|---:|---:|---:|')
for n,(rows,cases,sec,peak) in data.items():
    ok=sum(x['pass'] for x in cases if 'tolerance_fraction' in x) if cases else 60
    budget=sum(x['pass'] for x in cases if x['name'].endswith('/budgets')) if cases else sum(all(x<=c for x,c in zip(row,lim)) for row,lim in zip(rows,[caps]*12+[pool]))
    p(f'| {n} | pass | {ok}/60 | {budget}/13 | {float(n not in controls and n!="linked_strong")} | {sec:.2f} | {peak:.1f} |')
p('\n## Headroom\n\nMargins are 100 × (1 − value / ceiling). Numerical checks and legal layouts are hard gates with zero failures allowed.\n')
p('| Suite | Axis | Pooled | Cap | Margin | Worst regime | Cap | Margin |\n|---|---|---:|---:|---:|---:|---:|---:|')
for s in suites:
    rows,cases,*_=data[s+'1']
    assert rows==data[s+'2'][0] and cases[1:]==data[s+'2'][1][1:]
    for k,col,a,b in zip(axes,zip(*rows),pool,caps):
        x,y=col[-1],max(col[:-1])
        assert x<=.85*a and y<=.85*b,(s,k,x,y)
        p(f'| {s} | {k} | {x:.9f} | {a} | {100*(1-x/a):.3f}% | {y:.9f} | {b} | {100*(1-y/b):.3f}% |')
p("""
W binds on the original linked-allele suites. It has more than 28% spare capacity on the reviewer distribution, where uniform groups are common. Tightening the shared ceiling to fit those panels would violate the required 15% margin on the original suites. L, R, B and S remain binding across both distributions.

## Negative controls

Nop leaves the starter untouched. Standalone computes the two observables independently on CPU, then the verifier rebuilds the original CUDA sources. Static uses correct device code with midpoint cuts. Strong uses the same correct kernels, nine grid, frequency and random starts, exact single, star and pair moves, then reranks translations with storage, both directions, skew and idle costs.

| Control | Pooled L / R / B / S / W | Regimes missing ≥2 axes | Pooled misses |
|---|---|---:|---|""")
for n in controls+['linked_strong']:
    rows=data[n][0]
    multi=sum(sum(x>cap for x,cap in zip(row,caps))>=2 for row in rows[:-1])
    misses=', '.join(k for k,x,cap in zip(axes,rows[-1],pool) if x>cap)
    p(f"| {n} | {' / '.join(f'{x:.7f}' for x in rows[-1])} | {multi} | {misses} |")
    if n in ('linked_strong','independent_baseline'): assert multi>=4
p("""
The nine-start control fails 11 reviewer regimes, ten on W and one on S. Its linked_strong rerun on the original development distribution fails both S and W together in GC bias, homopolymer, insertion and burst regimes. The status records that simultaneous count. The independently authored reviewer baseline interns all cuts, tries three demand-discounted skew penalties and descends exact marginal costs to convergence. It fails multiple budgets simultaneously on all 12 frozen reviewer regimes. The five distinct controls all score zero.

Run verify-panel.sh to check the frozen tests, handoff, solution digests and panel 20. The final Harbor job is recorded in verified/job. Earlier exploratory runs under repair/ predate the final verification and are excluded.
""")
(d/'A-REPORT.md').write_text('\n'.join(out)+'\n')
status=dict(status='ready_for_b',task_id=d.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=True,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['warp-cooperative sequence likelihoods','position-specific gap continuation moments','two-sided reusable fragment boundaries','block-aware directional CUDA scheduling'],wrong_controls_failed=len(controls),strong_baseline_failed_regimes=multi)
(d/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
