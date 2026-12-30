"""Recheck the frozen artifacts and generate the Round 1 receipts."""
from pathlib import Path
import json, re, subprocess
here=Path(__file__).resolve().parent
task=here.parents[1]/'tasks'/here.name
out=here/'results'
subprocess.run(['sha256sum','-c',out/'frozen.sha256'],cwd=task,check=True)
for p in (task/'tests').iterdir():
    expected=p.read_text().replace('SEED = 418271','SEED = '+(here/'holdout.seed').read_text().strip())
    assert expected==(here/'holdout'/p.name).read_text()
def read(name):
    return json.loads((out/(name+'.json')).read_text())
def gates(d):
    return {c['id']:c['details'] for c in d['cases'] if c['family']=='gates'}
def timing(name):
    log=(out/(name+'.log')).read_text()
    minutes,seconds=re.search(r'real\s+(\d+)m([0-9.]+)s',log).groups()
    return int(minutes)*60+float(seconds)
runs=['dev1','dev2','fresh1','fresh2']
controls=['r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
report=['''# Round 1 engineering report

## Scope

T11_BHI, neuro-signal, native Linux ARM64 CPU. The previous independent review was checked before edits. The archived version and the three original source links remain intact. See PROVENANCE.md for the upstream mapping. The original reader, tokenizer, annotation builder, span-pair head, legacy reward dispatcher and license ship unchanged. Each scored field runs the fixed PyTorch span pair, product, projection, relation and mention operations on synthetic candidate features. The decoder receives the resulting edge evidence. The active reward branch is called on linked annotation dictionaries from the reader, with exact incoming multiset intersection and measurement weights. No checkpoint, external data, training or patient-level clinical prediction is involved.

A source comparison in audit_surface.py confirms the executable bodies of both scoring methods and the echo tokenizer against the supplied upstream checkout. The inherited entity builder narrows an exception handler to ValueError when an edge points to a missing span. The Day-1 scan covers all task paths. Only the original MIT notice contains the required organizational attribution. The public manifest is in PUBLIC-HANDOFF.md.

## Structural change

The previous winner solved an offline posterior and balanced one document at a time. The new mode probabilities depend on unresolved review work and a three-field escalation window. The incoming queue is serviced before new review work arrives. Overflow transfers permanently and changes how later evidence is read. This makes the reference comparison affect future mode probabilities. The target integrates over its own histories. Committed graph selections instead determine the 16 service ledgers supplied on the next call. The verifier generates a batch only after receiving the preceding answers and scoring them. The worker has no future batch in its request and cannot replace past rows.

Each suite has 272 streams, 1,088 commitments, 5,440 paired fields and 87,040 audited graphs before extra fixtures and repeats. Chamber persistence, cyclic valve handoffs, clustered assertion discrepancies and mixed reporting drift have distinct site mixes, corruptions, mode transitions and service cadences. They exercise literal sides, unit boundaries, quantitative disagreement, assertion polarity, competing destinations and optional qualifiers. Six accuracy obligations use one ensemble. The service model, work units, pressure and capacities are synthetic extensions for testing an audit system. They have no clinical deployment interpretation.

## Verification

The independent grader enumerates legal graphs and propagates the two additive distributions with shared queue, escalation and latent mode. It compares exact fact counts and scores each emitted row. An isolated Python worker checks fixed files, logits, legacy behavior, types, input preservation and stdout. Repeated calls cover the boundaries and the last batch in each regime. Fixed gates operate on unrounded values. The public smoke has just one deterministic two-field call.

The reference implementation uses a separate fact representation and array-based probability propagation. It balances graph choices using local feature inner products, whole-path conditional replacement and joint exchanges across replica pairs. Those exchanges account for all affected downstream queue events and the two terminal CDF losses. A separate private exhaustive check traverses all 1,296 paths for each of six short two-batch cases, including carry, diversion and recovery. Both probability implementations agree with direct summation within 1e-12. See results/check.log.

## Reproduction

Build environment/ under the tag bmebench-a-bme-169-npjdigitalme-echograph-system-for:r1. Run crosscheck.sh, replay.sh, then verify.sh with each control directory name, or with dev or fresh plus the receipt name below. Run report.py after all receipts exist. Every run uses a disposable container, two CPUs, no network, no GPU and a 3 GiB cgroup with no additional swap. results/frozen.sha256 covers the final task. Development seed 418271 and a separate seed from system randomness drawn after locking the ceilings differ in only the SEED assignment. Earlier calibration runs are kept separately. The digest covers the complete worker response stream, including choices and audit triples. Wall times include Python startup and the test wrapper. The solution installer runs before the verifier clock.

|Run|Seed|Reward|Checks passed|Wall s|Sum of peak RSS MiB|Output SHA-256|
|---|---:|---:|---:|---:|---:|---|''']
for name in runs:
    d=read(name)
    assert d['reward']==1 and d['counts']['fail']==0 and d['counts']['pass']==294
    rss=sum(d['cases'][-1]['details']['peak_kib'])/1024
    report.append(f"|{name}|{d['summary']['seed']}|1.0|{d['counts']['pass']}|{timing(name):.3f}|{rss:.2f}|{d['summary']['digest']}|")
for x,y in [('dev1','dev2'),('fresh1','fresh2')]:
    assert read(x)['summary']==read(y)['summary'] and gates(read(x))==gates(read(y))
worst=max(map(timing,runs))
assert worst<=140
report.append(f'''
The slowest run used {worst:.3f} s, giving {560/worst:.2f}× margin to the internal guard and {600/worst:.2f}× to the outer deadline. Both pairs were deterministic.

## Headroom

Each cell gives the observed loss and 100 × (1 − loss / ceiling). The first four losses take square roots after averaging field errors. The last two average the resolution-normalized errors at batch ends. Pooled and individual ceilings both apply.
''')
axes=list(gates(read('dev1'))['pooled'])
def tablehead(label):
    return '|'+label+'|'+'|'.join(axes)+'|\n|---|'+'---:|'*len(axes)
report.append(tablehead('Population'))
margins=[]
for name in ['dev1','fresh1']:
    for group,values in gates(read(name)).items():
        assert all(v['passed'] for v in values.values())
        margins.extend(v['headroom'] for v in values.values())
        report.append('|'+name+' '+group+'|'+'|'.join(f"{v['value']:.7f} ({v['headroom']:.2f}%)" for v in values.values())+'|')
assert min(margins)>=15 and max(margins)<=24,(min(margins),max(margins))
report.append(f'''
All {len(margins)} measured margins span {min(margins):.2f}% through {max(margins):.2f}%. Hard integrity, graph and integer accounting checks admit zero errors.

## Private controls

The original solver workspace was reconstructed from the actual winning rollout edits. The archived 174-check replay earned 1.0 with identical pooled results and maximum regime deviation below 1e-12. See a-controls/r0_winner and results/replay.json. The exact same Python files were installed for the hardened run.

|Control|Reward|Completed streams|Failed regime gates|Failed pooled axes|Wall s|
|---|---:|---:|---:|---|---:|''')
assert read('replay')['reward']==1
for i,name in enumerate(controls):
    d=read(name)
    assert d['reward']==0
    stream=d['families'].get('stream',{}).get('pass',0)
    g=gates(d)
    failures=sum(not c['pass'] and c['family']=='gates' and c['id']!='pooled' for c in d['cases'])
    if i<3:
        assert stream==272 and failures==4 and all(c['pass'] for c in d['cases'] if c['family']!='gates')
    else:
        assert 'implement the audit counts' in (out/(name+'.log')).read_text()
    busted=', '.join(k for k,v in g.get('pooled',{}).items() if not v['passed'])
    report.append(f"|{name}|0.0|{stream}|{failures if g else '—'}|{busted or 'API failure'}|{timing(name):.3f}|")
report+=['','### Pooled control losses','',tablehead('Control')]
for name in controls[:3]:
    report.append('|'+name+'|'+'|'.join(f"{v['value']:.7f}" for v in gates(read(name))['pooled'].values())+'|')
report.append('''
The archived winner failed every axis in all four regimes and in the pool. The strong comparator uses the full new target, exact audits, local weighted balancing with coordinate refinement and four starts of nine sweeps over every pair. It evaluates all subsets of score-changing field swaps per pair, respecting commitments and recomputing both terminal distributions. It preserves the independently selected field multisets. Its prefix error exceeds 1.240 in every regime and its pooled flow error exceeds 0.1150. The decoupled version also computes exact targets and balances local features but links the rows without joint refinement. Both keep the real interfaces. The standalone installation passes the public smoke in its own directory while leaving the imported package untouched. The no-op leaves the starter as supplied. The last two fail on the missing workspace audit branch.

Full values, gate decisions and diagnostics are in the JSON and log files under results/. These are mechanical discrimination checks. A new blind solver trial and independent review are still separate stages.
''')
(here/'A-REPORT.md').write_text('\n'.join(report))
status=json.loads((here/'round0/A-STATUS.json').read_text())
status.update(status='ready_for_b',round=1,wrong_controls_failed=5,strong_baseline_failed_regimes=4,
              oracle_rewards={x:read(x)['reward'] for x in runs},control_rewards={x:read(x)['reward'] for x in controls},
              r0_replay_reward=1.0,headroom_pct=[min(margins),max(margins)],min_runtime_margin=560/worst,
              seeds=[read('dev1')['summary']['seed'],read('fresh1')['summary']['seed']])
status['real_system_mechanisms'][-1:]=['batch-causal mode routing under finite review capacity',
    'irreversible transfer accounting and delayed escalation','cumulative and escalation-stratified content score distributions']
(here/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
