import json
from datetime import datetime
from pathlib import Path
b=Path(__file__).resolve().parent
a=b.parent
task=a.name
def read(p):
    return json.loads(p.read_text())
data={}
def harbor(agent):
    job=a.parents[1]/'synth/b-verify-jobs'/(task+'-'+agent)
    trial=next(job.glob('*/result.json')).parent
    result=read(trial/'result.json')
    assert result['exception_info'] is None and read(job/'result.json')['stats']['n_errored_trials']==0
    data[agent]=read(trial/'verifier/results.json')
    def duration(obj):
        return (datetime.fromisoformat(obj['finished_at'])-datetime.fromisoformat(obj['started_at'])).total_seconds()
    return [agent,(trial/'verifier/reward.txt').read_text().strip(),duration(read(job/'result.json')),duration(result['verifier']),0]
runs=[harbor(x) for x in ('oracle','nop')]
for name in ('standalone-bypass','decoupled','strong-competent-baseline','balanced'):
    data[name]=read(b/name/'logs/results.json')
def strip_time(d):
    return [{k:v for k,v in x.items() if k!='seconds'} for x in d['cases']]
assert strip_time(read(b/'balanced/first.json'))==strip_time(data['balanced'])
assert strip_time(read(b/'nop/logs/results.json'))==strip_time(data['nop'])
o=data['oracle']['cases'][1:]
s=data['strong-competent-baseline']['cases'][1:]
c=data['balanced']['cases'][1:]
axes=['Lineage','Marker','Dispersion','Change']
failures=[(i,j) for i,x in enumerate(s) for j in range(4) if x['penalties'][j]>x['limits'][j]]
tight=min((1-x['penalties'][j]/x['limits'][j],i,j) for i,x in enumerate(c) for j in range(4))
def compare(i,j):
    return f"{c[i]['name']} {axes[j]} oracle={o[i]['penalties'][j]!r}, balanced={c[i]['penalties'][j]!r}, linear={s[i]['penalties'][j]!r}, ceiling={c[i]['limits'][j]!r}"
defect='COMPETENT_BASELINE_PASSES: 24-start greedy selection with best single exchanges and a sum of squared normalized penalties earned 1.0 twice (14/14). Tightest comparison '+compare(*tight[1:])+'. Pooled comparisons '+ ' | '.join(compare(-1,j) for j in range(4))
(a/'B-STATUS.json').write_text(json.dumps(dict(status='needs_a_repair',task_id=task,defects=[defect]),indent=2)+'\n')
out=[]
def table(header,rows):
    out.append('| '+' | '.join(header)+' |')
    out.append('|'+ '---|'*len(header))
    for row in rows:
        out.append('| '+' | '.join(map(str,row))+' |')
    out.append('')
out.append("""# Independent grading report

**Disposition — needs_a_repair.** The balanced classical control earned 1.0 in two fresh builds. All numerical errors and scores matched exactly across repetitions. The frozen suite does not discriminate reliably at the published limits.

## Independence and execution

The initial public manifest matched all 17 files. Review found no paper identifiers, personal bylines, source links, host identifiers or private paths in the public files. The license retains the institutional copyright. The authorized ARM64 base starts as root. The CPU specification agrees with zero GPUs. I set the Harbor environment network mode to no-network after discovering the default was public. This changes the handoff hash for task.toml.

The existing tests were moved unopened to pre-b-tests. I froze the replacement suite in b-controls/frozen.sha256 before inspecting the solution. No prior round strategy was supplied. The actual C++ tree and Skygrid implementations feed an event sweep through the fixed driver. The verifier hashes protected files, compiles in a fresh directory, and applies a syscall filter before candidate initialization. It restricts file opening, networking and process creation. This is defense in depth and cannot prove the absence of arbitrary compiler or runtime exploits.

Every case runs in its own process with a 2 GiB address limit, 32 MiB output cap and 30 second timeout. Compilation has 100 seconds. Invalid output dimensions, nonfinite values, malformed indices, duplicates, excess output and crashes fail closed. The contract gives no behavior for malformed biological inputs, so all generated inputs are valid.

## Reference and scoring

Twelve seeds use 801703 + 919 times the zero-based case number. Descendant masks locate marks before masking. A reverse index pass propagates terminal bits and lineage labels. The evaluator splits at knots and integrates the reciprocal curve analytically for both the labelled coalescent likelihood and the visible bundle probability recurrence. It checks the simplex, all coordinates and every log ratio. Full corrected weights center dispersion. The three prefix penalties have equal weight, as do the twelve cases in the pooled row. The 14 mandatory checks are integration, 12 ensembles and the pooled result.

The rows below cover step boundaries, interpolation, staggered sampling, subtree masking, dense flips including 256 on one edge, overlapping marks, coincident nodes, a population trough, low flip rates, large negative dates, nearly equal knot values and alternating curve types. Repeated probes occur throughout.

## Native Harbor 0.28.0

Both jobs ran through Docker under synth/b-verify-jobs using the task ID with the agent suffix. Durations use Harbor timestamps.
""")
table(['Agent','Reward','Job seconds','Verifier seconds','Exceptions'],runs)
out.append(f"The 600 second timeout is {600/runs[0][3]:.2f} times oracle verification time. Headroom below is 100 × (1 − measured / limit).\n")
table(['Oracle check','Maximum error','Limit','Headroom'],[[name,e,l,f'{100*(1-e/l):.4f}%'] for j,(name,l) in enumerate(zip(['Log ratio','Probability','Mass','Range excursion'],[2e-8,2e-9,1e-10,1e-12])) for e in [max(x['errors'][j] for x in o[:-1])]])
out.append('## Discrimination controls\n')
table(['Implementation','Pass','Fail','Reward'],[[name,d['counts']['pass'],d['counts']['fail'],float(d['counts']['fail']==0)] for name,d in data.items()])
out.append("""The standalone driver compiled separately and emitted a fixed simplex and index list. Its protected driver change failed integration, so all dependent checks failed closed. The decoupled control computes the biological targets correctly and takes the first 4F draws. The untouched starter also matched the native nop results in a separate offline run.

Both competent controls use an independent parent-index MRCA walk, recursive marker propagation and the supplied density routine. Both construct weighted feature Gram matrices, use 24 seeded greedy starts with varied initial choices and repeatedly take the best improving single exchange across cache blocks or unused draws. The linear objective sums penalties divided by the applicable case limits. It fails dispersion in step knots, smooth growth and bottleneck. The balanced version sums squares of the same ratios. It passes every row without annealing, joint multi-swap moves or case-specific parameters.

The control sources and logs are in b-controls. Run bash b-controls/check.sh with the control directory name from the repository root using the full relative script path. For nop supply the absolute environment directory as the second argument.

## Full comparison

The last column gives oracle headroom. Values are unrounded Python double representations except percentages.
""")
table(['Case','Axis','Oracle','Linear','Balanced','Ceiling','Margin'],[[x['name'],axis,x['penalties'][j],s[i]['penalties'][j],c[i]['penalties'][j],x['limits'][j],f"{100*(1-x['penalties'][j]/x['limits'][j]):.2f}%"] for i,x in enumerate(o) for j,axis in enumerate(axes)])
out.append("""## Repair recommendation

Recalibrate the public quality limits and ensemble design together. Include the balanced control during calibration and validate on fresh independent cases. Require failure in at least two regimes while preserving at least 15% oracle margin. The current minimum panel margin is about 48%, well above the preferred 15–24% range. No limits or hidden workloads were changed after observing the oracle.""")
(a/'B-REPORT.md').write_text('\n'.join(out)+'\n')
