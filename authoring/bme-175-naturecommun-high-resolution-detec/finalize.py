"""Build the repair report from the real verifier outputs."""
from pathlib import Path
import json, ast
from itertools import product
a=Path(__file__).resolve().parent
r=a/'repair'
task=a.parents[1]/'tasks'/a.name
def result(name, suite='dev', rep=1):
    return json.loads((r/f'{name}-{suite}-{rep}.json').read_text())
def measured(x,mode,key):
    if mode=='Pooled':
        return x['pooled_metrics'][key]
    return max([row[key] for row in x['regime_metrics'].values()], key=lambda cell:cell['rate'])
def ratecell(x):
    return f"{x['rate']:.6f} | {100*(1-x['rate']/x['limit']):.2f}%"
def rates(x):
    return ' | '.join(f"{v['rate']:.6f}" for v in x.values())
def failed(x):
    return {reg[:3]:[k for k,v in row.items() if not v['pass']] for reg,row in x['regime_metrics'].items()}
def multi(x):
    return sum(len(keys)>=2 for keys in failed(x).values())
def header(fields):
    out('| '+' | '.join(fields)+' |')
    out('|'+'---|'*len(fields))
notes=[(r/'report_intro.md').read_text()]
out=notes.append
labs=['Private miss','Shared miss','False discovery','Altered-bin error','Breakpoint error']
dev, fresh=[result('oracle',s) for s in ('dev','fresh')]
keys=list(dev['pooled_metrics'])
out('## Docker verification\n')
out('The ARM64 dev image was built from the authorized base. check.sh runs the installed solution and test.sh with Docker networking disabled, two CPUs and 3 GiB of memory including swap. Each run uses a new disposable container. Time includes the full verifier workload. The digest covers all 36 decoded integer matrices in order.\n')
out('The independent verifier supplied by Role B is now the development suite. Its base seed is 739103. The smaller-subclone suite (file label fresh) uses base seed 22015439 and restricts shared events to three through six carriers, preserving any narrower existing range. This challenges transfer to smaller subclones. The blind suite uses base seed 9502373 with the unmodified regime definitions and was drawn after freezing the caller. The final holdout, base seed 48192733, was first drawn after freezing both the caller and thresholds. Two other seed sets provided calibration checks. All suites add 10007 times the zero-based regime index and 991 times the zero-based panel index. Only a private copy of the generator is modified. The exact changes appear in check.sh and repair/stress.py.\n')
header(['Suite','Repeat','Checks','Reward','Seconds','RSS MiB','Cgroup peak MiB','Prediction SHA-256'])
longest=0
for s,i in product(('dev','fresh','blind','holdout'), (1,2)):
    x=result('oracle',s,i)
    assert x['counts']=={'pass':89,'fail':0,'total':89} and x['reward']==1
    for k in ['prediction_sha256','regime_metrics','pooled_metrics']:
        assert x[k]==result('oracle',s)[k]
    peak=int((r/f'oracle-{s}-{i}.log').read_text().splitlines()[-1])/2**20
    longest=max(longest,x['elapsed_sec'])
    assert peak<=3072 and longest<120
    out(f"| {s} | {i} | 89/89 | 1.0 | {x['elapsed_sec']} | {x['peak_rss_mib']} | {peak:.1f} | `{x['prediction_sha256']}` |")
out(f'\nThe 600 s timeout is {600/longest:.1f}× the longest direct verification. The single public smoke check passed with the installed reference.\n')
out('## Headroom\n')
runs = [result('oracle',s) for s in ('dev','fresh','blind','holdout','stress','replica')]
out('Each limit binds most tightly on the largest observed error across the six full suites. Per-suite values follow. Margins above 28% occur on easier individual draws, especially shared-event misses when few carriers are missed. No pooled or regime ceiling has more than 28% margin at the largest measured error.\n')
header(['Lock','Metric','Ceiling','Largest rate','Margin'])
for mode,key in product(('Pooled','Worst regime'), keys):
    row=max([measured(x,mode,key) for x in runs], key=lambda v:v['rate'])
    assert .15<=1-row['rate']/row['limit']<=.24
    out(f"| {mode} | {labs[keys.index(key)]} | {row['limit']:.4f} | {ratecell(row)} |")
out('\n### Repeated suites\n')
header(['Lock','Metric','Ceiling','Development','Margin','Subclones','Margin','Blind','Margin'])
for mode,key in product(('Pooled','Worst regime'),keys):
    d,f,b=[measured(x,mode,key) for x in runs[:3]]
    assert d['limit']==f['limit']
    assert max(d['rate'],f['rate'])<=.85*d['limit']
    out(f"| {mode} | {labs[keys.index(key)]} | {d['limit']:.4f} | {ratecell(d)} | {ratecell(f)} | {ratecell(b)} |")
out('\n### Final holdout after calibration\n')
header(['Lock','Metric','Ceiling','Rate','Margin'])
for mode,key in product(('Pooled','Worst regime'),keys):
    v=measured(runs[3],mode,key)
    out(f"| {mode} | {labs[keys.index(key)]} | {v['limit']:.4f} | {ratecell(v)} |")
out('\n### All regime margins\n')
header(['Suite','Regime']+labs)
for name,x in [('Dev',dev),('Subclones',fresh),('Blind',runs[2]),('Holdout',runs[3])]:
    for reg,row in x['regime_metrics'].items():
        out(f"| {name} | {reg[:3]} | "+' | '.join(f"{v['headroom_pct']:.2f}%" for v in row.values())+' |')
out('\n### Additional seed checks\n')
out('Four additional full-suite draws keep the original carrier distributions. A preliminary single-scale proposal failed the shared-miss lock on seed 31796281. The initial multiscale proposal reduced that worst error from 0.13436 to 0.09231. In a further smaller-subclone experiment (seed 22015439), shared misses reached 0.03406 against a preliminary 0.033 pooled limit. More sensitive peer weighting then reduced them to 0.02419. This panel set was used for development before the final replay. On seed 69583921 an initial 0.072 false-discovery ceiling gave 14.02% worst headroom, which motivated the final calibration. All draws are retained below. Following the blind draw we adjusted the regime false-discovery ceiling from 0.076 to 0.0775 and the pooled breakpoint ceiling from 0.150 to 0.1495. The original limits were 0.181 and 0.265 respectively. Seed 9502373 was first evaluated after the caller was frozen. These checks capture seed variability, including large margins on easier draws.\n')
header(['Seed','Lock']+labs)
for seed,s in [(31796281,'stress'),(69583921,'replica'),(9502373,'blind'),(48192733,'holdout')]:
    x=result('oracle',s)
    assert x['reward']==1. and all(v['headroom_pct'] >= 15 for row in [x['pooled_metrics'], *x['regime_metrics'].values()] for v in row.values())
    for mode in ['Pooled','Worst regime']:
        out(f'| {seed} | {mode} | '+' | '.join(f"{measured(x,mode,k)['rate']:.6f}" for k in keys)+' |')
out('\n### Panel adaptation\n')
out('The first panel in each example was refit from its observations and supplied QC fields. Dropout values compare the simulator settings with posterior transition estimates. Event rates compare observed truth starts per available background opportunity (including the left edge) with the fitted entry probability. Durations are means in bins. These estimates are diagnostics only. See repair/fit_check.py.\n')
header(['Panel','Dropout entry','Fit','Dropout duration','Fit','Event entry','Fit','Event duration','Fit'])
for line in (r/'fit.log').read_text().splitlines():
    reg,*floats=line.split()
    out('| '+reg+' | '+' | '.join(f'{float(v):.5f}' for v in floats)+' |')
out('\n### Single-factor regressions\n')
out('These are new diagnostic panels, three per row, generated with regression.py. They approximate the reported counterexamples. They are separate from the 36-panel grading suites.\n')
header(['Conditions']+labs)
for title,line in zip(['3–18 bins, mean dropout 2.4','25–78 bins, mean dropout 2.4','3–18 bins, mean dropout 7','Sparse 3–18 bins, mean dropout 2.4'],(r/'regression.log').read_text().splitlines()[-4:]):
    x=ast.literal_eval(line[line.index('{'):])
    out(f'| {title} | {rates(x)} |')
out('\n## Wrong controls\n')
out('Every control runs through the same verifier. The untouched and standalone submissions fail when the protected pipeline encounters an unimplemented stage. The static control combines per-bin likelihoods with fixed weights and enforces the legal duration and gap rules. The strong control installs the exact two editable sections of Role B’s independent solver. It uses median polish, folded beta-binomial evidence, a 21-state duration and dropout Viterbi decoder and a second pass with sibling support. No artifacts or labels are provided to any solver.\n')
header(['Suite','Control','Reward','Passed','Regimes failing','Regimes failing ≥2 axes','Pooled failures'])
for name, suite in [('nop','dev'),('standalone_bypass','dev'),('decoupled_or_static','dev'),('strong_competent_baseline','dev'),('strong_competent_baseline','fresh')]:
    x=result(name,suite)
    assert x['reward']==0
    c=x['counts']
    f=failed(x)
    pooled=sum(not v['pass'] for v in x['pooled_metrics'].values())
    if name=='strong_competent_baseline':
        assert multi(x)>=4 and pooled>=2
    out(f"| {suite} | {name} | 0.0 | {c['pass']}/{c['total']} | {sum(bool(v) for v in f.values()) if f else 'n/a'} | {multi(x) if f else 'n/a'} | {pooled if f else 'n/a'} |")
out('\n### Strong baseline per regime\n')
header(['Suite','Regime']+labs)
for s in ['dev','fresh']:
    x=result('strong_competent_baseline',s)
    for reg,row in [*x['regime_metrics'].items(),('All', x['pooled_metrics'])]:
        vals=[f"{v['rate']:.5f}" if v['pass'] else f"**{v['rate']:.5f}**" for v in row.values()]
        out(f'| {s} | {reg[:3]} | '+' | '.join(vals)+' |')
out('\nBold cells exceed the limit. The status file counts regimes failing at least two axes on the original suite. The full per-check JSON and cgroup measurements are in repair/. The scripts replay.sh, controls.sh and harbor.sh reproduce the main suites, control runs and native Harbor jobs respectively.\n')
out('## Native Harbor 0.28.0 and handoff\n')
for agent in ('nop','oracle'):
    job=json.loads((r/'jobs'/agent/'result.json').read_text())
    assert job['stats']['n_completed_trials']==1 and job['stats']['n_errored_trials']==0
    file=next((r/'jobs'/agent).glob('*/verifier/results.json'))
    y=json.loads(file.read_text())
    assert y['reward']==(agent=='oracle')
    if agent=='oracle':
        assert y['prediction_sha256']==dev['prediction_sha256']
    out(f"Harbor {agent} scored {y['reward']} with {y['counts']['pass']}/{y['counts']['total']} checks in {y['elapsed_sec']} s and no Harbor exceptions.\n")
out('The public tree has eight files. PUBLIC-HANDOFF.md lists their SHA-256 hashes. No hosted frontier-agent trial was run. Control results establish discrimination against the measured implementations only.')
(a/'A-REPORT.md').write_text('\n'.join(notes)+'\n')
seed=json.loads((a/'seed_spec.json').read_text())
status=dict(status='ready_for_b',task_id=a.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['Phased allele and normalized depth preparation','Diploid-anchored Poisson-lognormal and beta-binomial evidence','Joint dosage and homolog dropout smoothing with panel-specific transition estimates','Lineage-supported segmentation and constrained posterior decoding'],wrong_controls_failed=4,strong_baseline_failed_regimes=multi(result('strong_competent_baseline')))
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
