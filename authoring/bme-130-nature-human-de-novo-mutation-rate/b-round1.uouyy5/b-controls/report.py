from pathlib import Path
from datetime import datetime
import json
b=Path(__file__).resolve().parent
a=b.parent
jobs=b.parents[2]/'synth/b-verify-jobs'
def read(f):
    return json.loads(f.read_text())
def fetch(dir):
    d=read(dir/'results.json')
    d['reward']=float((dir/'reward.txt').read_text())
    return d
def native(mode):
    root=jobs/(a.name+'-'+mode)
    assert read(root/'result.json')['stats']['n_errored_trials']==0
    trial=next(root.glob('*/result.json'))
    r=read(trial)
    assert not r['exception_info']
    v=r['verifier']
    dt=lambda k:datetime.fromisoformat(v[k].replace('Z','+00:00'))
    data=fetch(trial.parent/'verifier')
    data['time']=(dt('finished_at')-dt('started_at')).total_seconds()
    return data
oracle=native('oracle')
nop=native('nop')
controls={name:fetch(b/name/'log') for name in ('nop','standalone-bypass','static','strong','joint')}
strong=controls['strong']
joint=controls['joint']
def losses(d):
    return {(k,m):v for k,f in d['families'].items() for m,v in f.get('scores',{}).items()}
O,S,J=map(losses,[oracle,strong,joint])
assert len(O)==len(S)==len(J)==78
delta=max(abs(O[key]['loss']-J[key]['loss']) for key in O)
assert delta<1e-12
assert oracle['reward']==joint['reward']==1 and nop['reward']==0 and oracle['time']*4<=600
assert all(d['reward']==0 for k,d in controls.items() if k!='joint')
assert len({k for (k,m),v in S.items() if not v['passed'] and k!='pooled'})>=2
assert min(1-v['loss']/v['limit'] for v in O.values())>=.15
lines=[f"""# Round 0 independent verification

**Ready for C.** Native Harbor passed the oracle and rejected nop without exceptions. The independent joint solver passed all 78 gates with maximum absolute loss difference {delta:.3g} against the oracle. All four negative controls earned zero. This is the repair of round 0. There is no prior round winner.

## Scope and independence

All nine public hashes matched PUBLIC-HANDOFF.md. Manual inspection found no identifying paper, host, account or repository references in the public files. The authorized compbio-gpu arm64 base inherits root. The contract and zero GPU allocation specify CPU execution. No scoring ambiguity surfaced.

The previous tests and B records were moved unopened to blind-backup.X89eRe. I derived the simulator, grader and joint calibration model from the public contract and froze the five test files in b-controls/freeze.sha256 before starting Harbor or reading the solution. The calibration model explicitly integrates the two parental orientations and primary offset for each sibling-state pair, then performs joint forward and backward inference.

After freezing, I checked upstream revision e12aca6b49ee7208952467db4a2a9e2f79b98efb. The installed operators retain sibling subset enumeration, complementation and transition distances from code/inheritance_vectors/viterbi.py and specialize the two assignments in pipelines/tandem-repeats/helpers/consistency.py to pure repeats. The oracle consumes the residuals, marker memberships, sibling states and transition distances.

## Execution and workloads

Harbor runs /tests/test.sh in the main container. The script initializes failure results and cleans its temporary directory on exit. The grader checks the driver and prefix hashes and file type and size. Only three regular submission files are staged. An unprivileged worker with single-threaded numerical libraries receives fresh read-only arrays, invokes panel.run and returns fixed-size binary predictions. The parent retains all truth, samples peak RSS every 50 ms, checks final child high water usage and enforces the 580 s deadline from staging. Code-object checks and profiling verify the installed operators ran. Tracing alone cannot prove how much a submission relied on each intermediate.

Each panel must meet the shape, finiteness, probability, interval, simplex and depth rules. The private negative.py check exercised all 72 generated inputs and rejected seven malformed predictions. Malformed raw panels are outside the interface. The grader counts 72 panel checks and 13 groups of six gates. Every check is mandatory. Losses use summed denominators and chromosome-specific motif groups. The random seed is [87139, regime index, replicate] in cohort.py order, with six replicates per regime.

| Regime | Stress |
|---|---|
| linked | Tight linkage and the two-row, two-sibling boundary |
| phase | Frequent shared marker reversals |
| sparse | 55% marker missingness |
| hotspots | Sixfold changes in switch probability |
| stutter | Shared offsets and broad primary length errors |
| dropout | Repeated sampling from one homolog |
| confirmation | Sparse orthogonal calls |
| uninformative | Ties, cross-parent collisions and uncertain orientation |
| maternal | Predominantly maternal events |
| paternal | Predominantly paternal events |
| no_desc | No offspring confirmation |
| blackout | Central half of each chromosome lacks markers |

## Harbor 0.28.0 and Docker replays

| Run | Reward | Cases passed | Cases failed | Gates passed | Gates failed or blocked | Verify seconds | Peak worker KiB |
|---|---:|---:|---:|---:|---:|---:|---:|"""]
for label,data in [('Harbor oracle',oracle),('Harbor nop',nop),*controls.items()]:
    g=sum(v['passed'] for v in losses(data).values())
    c=data['counts']
    lines.append(f"| {label} | {data['reward']} | {c['pass']} | {c['fail']} | {g} | {78-g} | {data.get('time',data['elapsed']):.6f} | {data['peak_kib']} |")
lines.append(f"""
Both native runs recorded zero exceptions. Harbor times use the trial verifier timestamps. Manual times use the grader clock. The 600 s timeout is {600/oracle['time']:.2f} times native oracle verification. The worker limit is 3,145,728 KiB.

Nop reaches the starter exception. The compilable standalone driver estimates inheritance directly from markers and fails driver integrity. The static control uses nearest primary residuals and unsmoothed markers. The strong baseline uses exact observation probabilities and two passes of four-state child smoothing. The first pass supplies flanking marker evidence for other siblings. Their likelihoods update all 48 combinations of shared phase, orientation and bias for each focal child. The second pass integrates these weights with repeat evidence, producing coherent edge and event marginals. It passes all hard constraints but fails both inheritance and crossover in phase, hotspots, blackout and pooled.

## Reproduction and gate details

From the repository root run bash authoring/{a.name}/b-controls/native.sh and bash authoring/{a.name}/b-controls/replay.sh nop standalone-bypass static strong joint. Run python3 authoring/{a.name}/b-controls/report.py to validate the records. Native logs are under synth/b-verify-jobs/{a.name}-{{oracle,nop}}. The phase counterexample uses generate('phase', j) for j from 0 through 5. Sum the six numerator and denominator arrays before division.

Headroom is 100 × (1 − loss / ceiling). Comparisons use unrounded values.

| Scope | Axis | Oracle | Strong | Ceiling | Oracle headroom | Strong result |
|---|---|---:|---:|---:|---:|---|""")
for k in sorted(O,key=lambda x:x[0]!='pooled'):
    v=O[k]
    lines.append(f"| {k[0]} | {k[1]} | {v['loss']:.17g} | {S[k]['loss']:.17g} | {v['limit']} | {100*(1-v['loss']/v['limit']):.2f}% | {'pass' if S[k]['passed'] else 'fail'} |")
(a/'B-REPORT.md').write_text('\n'.join(lines)+'\n')
status=dict(status='ready_for_c',task_id=a.name,harbor_oracle_reward=oracle['reward'],harbor_nop_reward=nop['reward'],oracle_verify_sec=oracle['time'],total_hidden_cases=85,wrong_controls_failed=4,independent_oracle_verified=True)
(a/'B-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
