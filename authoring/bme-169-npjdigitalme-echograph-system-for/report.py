"""Validate private receipts and emit the Role A review packet."""
from pathlib import Path
import hashlib,json,re,subprocess
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
out=a/'results'
seed=int((a/'holdout.seed').read_text())
subprocess.run(['python3',a/'audit_surface.py'],check=True)
subprocess.run(['sha256sum','-c','SHA256SUMS'],cwd=a/'a-controls/r1_winner',check=True)
for p in (t/'tests').iterdir():
    expected=p.read_text()
    for i in range(4):
        expected=expected.replace(f'"seed": {720187+i},',f'"seed": {seed+i},')
    assert expected==(a/'holdout'/p.name).read_text()
def read(name):
    return json.loads((out/(name+'.json')).read_text())
def timing(name):
    minutes,seconds=re.search(r'real\s+(\d+)m([0-9.]+)s',(out/(name+'.log')).read_text()).groups()
    return round(int(minutes)*60+float(seconds),3)
def gates(name):
    return [c for c in read(name)['cases'] if 'ceiling' in c.get('metrics',{})]
def failures(name):
    return sorted({r['family'] for r in gates(name) if r['family'].startswith('regime_') and not r['passed']})
def score(name):
    d=read(name)
    assert float((out/(name+'.log')).read_text().strip().splitlines()[-1])==d['reward']
    assert (d['counts']['fail']==0)==bool(d['reward'])
    return d['reward']
original=Path(json.loads((a/'HARBOR-SOL62M-R1.json').read_text())['attempts'][0]['trial_dir'])
archive=json.loads((original/'verifier/results.json').read_text())
replay=read('replay')
assert replay['counts']==archive['counts']==dict(total=64,**{'pass':64,'fail':0})
assert all(replay['metrics'][k]==archive['metrics'][k] for k in ('pooled','regimes'))
assert (out/'replay.log').read_text().strip().endswith('1.0')
subprocess.run(["python3",a/"audit_receipts.py"],check=True)
runs=['dev1','dev2','fresh1','fresh2']
controls=['r1_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
doc=['''# Round 2 engineering report

## Service and scope

The live task extends the CPU echocardiography report review service in T11_BHI on the neuro-signal stack. The archived Round 1 files and prior independent review remain available. The source record in PROVENANCE.md separates the upstream report extraction and weighted fact evaluation from the synthetic service model.

The verifier constructs every statistical field through the clean reader and PyTorch relation head. It uses token spans, span-pair products, relation scores, mention contributions and typed directed attachments. The service scores complete incoming fact multisets with literal text, multiplicity and measurement weighting. It calls the submitted audit on standalone and materialized graphs. There are no patient records or downloaded weights.

The unchanged modules and MIT notice were checked against the archived package. audit_surface.py compares the scorer and tokenizer bodies directly with the source checkout and checks the frozen hashes and identifier scan. The inherited entity builder narrows the missing-span exception to ValueError. The required notice retains the original organizational copyright. PUBLIC-HANDOFF.md lists the ten public files. Only one deterministic two-field sanity call ships in smoke.py.

## Structural changes

The winning decoder tracked separate distributions of diverted work and cumulative agreement, then adjusted rows and exchanged field selections. Two paths with equal matched mass can now schedule different second reads. A slot-specific unsupported assertion, measurement, anatomy or gauge addition can send a callback across a batch boundary. Two fields later it consumes capacity, shifts mode probabilities and changes the within-mode distribution of legal graphs. The same service capacity covers both stages. Excess work transfers irreversibly and renews a three-field escalation.

A threshold on cumulative transfers can change at every boundary. The threshold affects routing and partitions the cumulative agreement distribution. The handoff distribution also depends on the next callback and escalation together. The old separate distributions no longer determine these targets. For both laws the service accounts for every unit of incoming work, callbacks, service, new work and transfers. The worker receives only the current batch, earlier evidence and its own fixed row histories. The grader owns the ledger. No future batches enter worker requests. The independent target never conditions on candidate rows.

One suite comprises 384 streams, 1,536 commitments, 7,680 scored fields and 122,880 row-level graph decisions. Pressure, cascade, contention and drift differ in evidence, contention, service, recovery and overflow routing. Local annotation and weighted fact errors compete with queue and diversion distributions and two joint cumulative score requirements. The two event losses discount unavoidable rounding to a legal 16-vote histogram per field. The two cumulative losses use the entrywise resolution scale. Each axis has a pooled ceiling stricter than the aggregate implied by the four individual limits. All limits use the same 16 rows.

## Independent checks

The grader propagates the joint law by sparse scatter over reachable service states, mode and cumulative mass. The oracle uses a separate graph representation and a compiled transfer on contiguous mass distributions. It optimizes complete continuations and paired subpath exchanges, accounting for the effect on both endpoint partitions. The objective uses residuals since the independent histogram minimum is fixed for any one field.

The private crosscheck enumerated 6,561 paths for each of six two-batch fixtures, including two choices with the same matched mass but different callback bits. The largest discrepancy from direct summation was 2.45e-15 or less. The Brier floor matched exhaustive enumeration of all 153 three-event histograms on each of 20 targets. See results/check.log.

## Reproduction and oracle runs

Build environment/ as bmebench-a-bme-169-npjdigitalme-echograph-system-for:r2 on Linux ARM64. Use crosscheck.sh, replay.sh and verify.sh in this directory. The latter takes dev, fresh or a control directory name followed by an optional receipt name. The wrappers specify automatic removal, two CPUs, four thread variables at two, 4 GiB RAM, no network and no GPU. The grader separately caps combined peak RSS at 3 GiB. Run report.py to check the receipts.

The hashes in results/frozen.sha256 cover the task before drawing the fresh seed. Development uses seeds 720187 through 720190. The holdout differs only in the four workload seeds. Earlier pilot measurements in calibration/ used provisional metrics and limits and do not count toward the verdict. Wall times include the verifier wrapper and Python startup after installation. Each digest covers returned audit triples and graph choices, including repeated calls.

|Run|First seed|Reward|Checks|Wall s|Peak sum MiB|Output SHA-256|
|---|---:|---:|---:|---:|---:|---|''']
for name in runs:
    d=read(name)
    assert score(name)==1 and d['counts']['pass']==64 and len(gates(name))==30
    m=d['metrics']
    doc.append(f"|{name}|{seed if name.startswith('fresh') else 720187}|1.0|64/64|{timing(name):.3f}|{m['total_rss_kib']/1024:.1f}|{m['output_sha256']}|")
maxdiff=0
for x,y in [('dev1','dev2'),('fresh1','fresh2')]:
    m,n=read(x)['metrics'],read(y)['metrics']
    assert m['output_sha256']==n['output_sha256']
    assert m['pooled']==n['pooled']
    for key,values in m['regimes'].items():
        for axis,val in values.items():
            other=n['regimes'][key][axis]
            if val != other:
                import math
                assert abs(val-other)<=math.ulp(val)
                maxdiff=max(maxdiff,abs(val-other))
worst=max(map(timing,runs))
assert worst<=140,worst
doc.append(f"""
Both pairs matched exactly on all graph choices, audit triples, pooled metrics and pass/fail decisions. The fresh metrics matched exactly. The pressure Annotation loss in the development repeat varied by one float64 step ({maxdiff:.3g}), consistent with the grader summing over unordered keys. This diagnostic difference has no effect on acceptance. The frozen verifier is unchanged. The slowest verifier run had {560/worst:.2f}× headroom against the internal 560 s limit and {600/worst:.2f}× against the outer deadline.

## Continuous headroom

Each cell shows the loss and 100 × (1 − loss / ceiling). Integer, integrity and legality checks admit zero errors.
""")
axes=list(read('dev1')['metrics']['pooled'])
def header(label):
    return '|'+label+'|'+'|'.join(axes)+'|\n|---|'+'---:|'*len(axes)
doc.append(header('Suite and scope'))
margins=[]
for name in ['dev1','fresh1']:
    rows=gates(name)
    for i in range(0,30,6):
        data=[r['metrics'] for r in rows[i:i+6]]
        margins.extend(m['headroom_pct'] for m in data)
        doc.append('|'+name+' '+rows[i]['family']+'|'+'|'.join(f"{m['value']:.7f} ({m['headroom_pct']:.2f}%)" for m in data)+'|')
assert min(margins)>=15 and max(margins)<=24,(min(margins),max(margins))
doc.append(f'''
The 60 margins span {min(margins):.2f}% to {max(margins):.2f}%. Initial testing with 80 streams per profile showed 26.73% headroom on contention Flow in the first validation draw. That suite is retained as calibration evidence. The final design increases the sample for this higher-variance profile to 144 independent streams and retains all other profiles at 80. The final holdout uses seeds {seed} through {seed+3}, drawn after the revised freeze.

## Discrimination

The ten workspace edits from the successful rollout were replayed on the archived starter. The reconstructed workspace passed 64/64 archived checks with the exact 30 archived metric values. See a-controls/r1_winner/README.md, replay.sh and results/replay.json. The identical code is tested on Round 2 without any compatibility changes. All statistical controls complete every stream with valid graphs.

|Control|Reward|Passed|Profiles missing a limit|Wall s|
|---|---:|---:|---:|---:|''')
for name in controls:
    d=read(name)
    assert score(name)==0
    c=d['counts']
    valid=name in controls[:3]
    if valid:
        assert len(gates(name))==30 and len(failures(name))==4
        assert all(r['passed'] for r in d['cases'] if 'ceiling' not in r.get('metrics',{}))
    else:
        assert any('NotImplementedError' in r['detail'] for r in d['cases'])
    n=len(failures(name)) if valid else 'API failure'
    doc.append(f"|{name}|0.0|{c['pass']}/{c['total']}|{n}|{timing(name):.3f}|")
doc.append('\n'+header('Pooled control'))
for name in controls[:3]:
    m=read(name)['metrics']['pooled']
    doc.append('|'+name+'|'+'|'.join(f"{m[k]:.7f}" for k in axes)+'|')
doc.append('\n'+header('Strong baseline'))
for k,m in read(controls[1])['metrics']['regimes'].items():
    doc.append('|'+k+'|'+'|'.join(f"{m[x]:.7f}" for x in axes)+'|')
assert len([r for r in gates('r1_winner') if not r['passed']])==30
doc.append("""
The previous winner misses all 30 statistical ceilings. The strong control shares the exact Round 2 target, independent graph initialization and all six objective terms. It tries six deterministic starts and ten sweeps of randomized cell order. It exactly minimizes each graph edit with full recomputation of the affected path through the end of the batch. The oracle can also replace entire continuations and jointly exchange multiple fields between rows. The control misses operational distribution ceilings in each profile despite valid audit, graph and resource checks.

The decoupled control uses the same target and minimizes field-local graph error without downstream assignments. The standalone control installs the full working solution in its own application directory and passes its smoke test there, leaving the required package unchanged. The no-op uses the supplied starter. Both of these fail at the required APIs. Per-case diagnostics and numeric limits are in results/ under the run names above.
""")
(a/'A-REPORT.md').write_text('\n'.join(doc))
status={k:v for k,v in json.loads((a/'round1/A-STATUS.json').read_text()).items()
        if k in ('task_id','subdomain','stack','gpu_required','repo_url','commit_sha')}
status=dict(status='ready_for_b',round=2,**status,
    real_system_mechanisms=['span-pair tensor and mention scoring','typed constrained relation extraction',
    'measurement-weighted incoming fact comparison','slot-specific delayed second reads',
    'joint quota, queue, callback and mode feedback','irreversible causal graph commitments',
    'Brier regret and joint cumulative agreement distributions'],
    wrong_controls_failed=len(controls),strong_baseline_failed_regimes=len(failures(controls[1])),
    oracle_rewards={n:score(n) for n in runs},control_rewards={n:score(n) for n in controls},
    r1_replay_reward=1.,r1_failed_quality_gates=30,headroom_pct=[min(margins),max(margins)],
    min_runtime_margin=560/worst,verifier_wall_sec={n:timing(n) for n in runs},
    seeds=[720187,seed],deterministic=True,max_repeat_loss_delta=maxdiff,quality_gates=30,profiles=4,
    manifest_sha256=hashlib.sha256((out/'frozen.sha256').read_bytes()).hexdigest())
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
print(json.dumps(status,indent=2))
