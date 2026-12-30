import json, hashlib
from limits import a,t,limits
from summarize import load
names,mean,mx=limits()
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','strong','adaptive']
def read(run):
    rows,data=load(run)
    d=a/'repair'/run
    score=float((d/'reward.txt').read_text())
    log=(d/'run.log').read_text().splitlines()
    assert len(rows)==26 and len(data)==18
    assert all(r['pass'] for r in rows if r['family']=='integration')
    assert int(log[2])<3*1024**3
    return rows,data,score,int(log[1].split()[1]),int(log[2])
table=[]
results=[]
times=[]
for suite in ['dev','fresh','blind']:
    rows,data,score,sec,mem=read(suite+'-oracle1')
    again,other,score2,sec2,mem2=read(suite+'-oracle2')
    assert score==score2==1 and data==other
    assert [r['output_sha256'] for r in rows if 'metrics'in r]==[r['output_sha256'] for r in again if 'metrics'in r]
    results.append(data)
    times.extend([sec,sec2])
    table.append(f'| {suite} × 2 | 1.0 | 26/26 | {sec}, {sec2} | {max(mem,mem2)} |')
assert max(times)<=120
metrics=[]
for stat,ceilings in [('mean',mean),('worst',mx)]:
    for key,limit in zip(names,ceilings):
        line=f'| {key} | {stat} | {limit} |'
        for data in results:
            vals=[r[key] for r in data]
            v=max(vals) if stat=='worst' else sum(vals)/len(vals)
            margin=100*(1-v/limit)
            line+=f' {v:.9f} | {margin:.2f}% |'
            assert 15<=margin<=24,(key,stat,margin)
        metrics.append(line)
wrong=[]
for mode in controls:
    rows,data,score,sec,mem=read('dev-'+mode)
    assert score==0
    failed=[r for r in rows if not r['pass']]
    means=', '.join(r['name'] for r in failed if r['family']=='means')
    bad=[r for r in failed if 'metrics'in r]
    double=[r['name'][-2:] for r in bad if len(r['failed'])>=2]
    if mode in controls[3:]:
        assert len(double)>=4
    wrong.append(f"| {mode} | 0.0 | {26-len(failed)}/26 | {len(bad)} | {means or 'none'} | {', '.join(double)} |")
assert load('dev-nop')[1]==load('dev-standalone_bypass')[1]
assert (a/"a-controls/implement.py").read_bytes()==(a/"b-controls/implement.py").read_bytes()
for path in (a/"b-controls/frozen.sha256").read_text().splitlines():
    digest,name=path.split()
    assert hashlib.sha256((a/"regression/tests"/name.split("/")[-1]).read_bytes()).hexdigest()==digest
report=(a/'report.md.in').read_text()+f"""
| Suite | Reward | Checks per run | Seconds | Peak cgroup bytes |
|---|---:|---:|---|---:|
"""+'\n'.join(table)+f"""

The 600 second budget is {600/max(times):.2f} times the longest run. Peak memory includes the parent and worker. Scan maxima, finite values, bounds, module integrity and exact replay are mandatory. Discrete checks allow zero failures.

## Quantitative reserve

Reserve is 100 × (1 − value / ceiling). Each row uses the same limits on all three suites.

| Axis | Statistic | Ceiling | Dev | Reserve | Validation | Reserve | Blind | Reserve |
|---|---|---:|---:|---:|---:|---:|---:|---:|
"""+'\n'.join(metrics)+"""

## Wrong controls on the development suite

| Control | Reward | Passed | Failed scans | Failed means | Scan IDs failing at least two axes |
|---|---:|---:|---:|---|---|
"""+'\n'.join(wrong)+"""

The standalone conjugate-gradient reconstruction runs separately in check-extra.sh. Its excluded file changes zero scored outputs. Static uses navigator-only calibration with a constant gain. The additional competent baseline combines robust shot updates and accelerated TV. Strong and adaptive are the two Role B joint complex TV controls. The final column counts simultaneous scan-level violations, excluding mean failures.
"""
(a/'A-REPORT.md').write_text(report)
seed=json.loads((a/'seed_spec.json').read_text())
status=dict(status='ready_for_b',task_id=a.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['complex coil Fourier encoding and adjoint','structured low-rank calibration patches','weighted and masked reverse score updates with data consistency','robust segmented phase calibration'],wrong_controls_failed=len(controls),strong_baseline_failed_regimes=len(double))
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
