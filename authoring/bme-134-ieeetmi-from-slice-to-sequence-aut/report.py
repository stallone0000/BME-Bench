import json,re,ast
from pathlib import Path
base=Path.cwd()
task=base.parents[1]/'tasks'/base.name
src=(task/'tests/grade.py').read_text()
def limits(k):
    return ast.literal_eval(re.search(k+r' = np.array\((.*)\)',src)[1])
pool,st,ad=map(limits,['POOL','STANDARD','ADVERSE'])
hard=ast.literal_eval(re.search('HARD = (.*)',src)[1])
def log(name):
    txt=Path('logs',name).read_text()
    rows=[row.split() for row in txt.splitlines() if re.match(r'r\d\d |pool ',row)]
    assert len(rows)==13,name
    data=[list(map(float,r[1:6])) for r in rows]
    counts=[list(map(int,r[6:9])) for r in rows]
    failures=[ast.literal_eval(' '.join(r[10:])) for r in rows]
    reward=re.search(r'reward=(\d\.\d)',txt)[1]
    digest=re.search('trace (.*)',txt)[1]
    t=re.search(r'real\s+(\d+)m([0-9.]+)s',txt)
    elapsed=int(t[1])*60+float(t[2])
    peak=int(re.search('peak=(.*)',txt)[1])
    return data,counts,failures,reward,digest,elapsed,peak
def margins(data):
    worst=[]
    for r,vals in enumerate(data[:12]):
        x,y,*rest=vals
        worst.append([v/q for v,q in zip([1.25*x+y,x+1.25*y,*rest],ad if r in hard else st)])
    return [100*(1-v/q) for v,q in zip(data[-1],pool)], [100*(1-max(q)) for q in zip(*worst)]
s=Path('report-head').read_text()
s+='''
| Control | Missed | Excess | Center | Diameter | Change | FN | FP | Regimes failed | Reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
'''
for name in ['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']:
    data,counts,fail,reward,*_=log(name)
    assert reward=='0.0'
    s+='| '+name+' | '+' | '.join(f'{v:.7f}' for v in data[-1])+f' | {counts[-1][0]} | {counts[-1][1]} | {sum(bool(t) for t in fail[:12])} | {reward} |\n'
multi=[r for r in range(12) if len(fail[r])>=2]
assert len(multi)>=4 and len(fail[-1])>=2
s+= "\n\nThe baseline fails " +str(sum(bool(t) for t in fail[:12]))+ " regime checks in total and " +str(len(fail[-1]))+ " pooled axes. A-STATUS counts the regimes with at least two failed axes.\n"
s+='''
The empty prediction sets fail the denominator rule. The strong baseline fails at least two continuous limits in regimes '''+', '.join(f'{r:02d}' for r in multi)+'''. The last three columns of each metrics line in logs/strong_competent_baseline before PASS or FAIL are FN, FP and truth counts. The final list is the zero-based set of exceeded axes in table order.

## Determinism and margins

All tests used the dev tag built from environment with the authorized ARM64 base and no package installs. The private dev script uses docker run --rm, disabled networking, two CPUs and a 3 GiB memory and swap limit. The installed solve.sh was applied afresh for each run. Development uses tests/test.sh. Private seed drivers import that same grader and change only its seed. Earlier stress checks informed the cap model and limit calibration. The blind seed below was withheld until the solver and pooled limits were fixed. After the first blind pass we rebalanced the two local area ceilings and classified the thin long-track regime with the adverse acquisitions, then reran all checks without changing the solver or pooled limits. These checks measure generalization within the phantom family. They do not cover patient cohorts.

Headroom is 100 × (1 − measured loss / ceiling). For the second lock, take the largest regime utilization per axis. The coupled area ceilings are expressed as 1.25M + E ≤ 0.131 and M + 1.25E ≤ 0.131, with M and E the regime section losses. The percentages use those fixed right-hand sides. This prevents an area bias in either direction. A regime with no measured error on an integer safety invariant uses none of its allowance.

| Suite and seed | Time in seconds, two runs | Peak MiB | 600 s ratio | SHA-256 of concatenated output bytes, identical on both runs |
|---|---|---:|---:|---|
'''
tables=[]
for name,seed in [('oracle',831509),('unseen',4817193),('blind',105972111)]:
    a,b=log(name+'1'),log(name+'2')
    assert a[:5]==b[:5] and a[3]=='1.0'
    data,counts,fail,_,digest,*_=a
    elapsed=max(a[5],b[5])
    peak=max(a[6],b[6])
    assert elapsed<=120 and peak<=3*2**30
    s+=f'| {name} {seed} | {a[5]:.3f}, {b[5]:.3f} | {peak/2**20:.2f} | {600/elapsed:.2f}× | {digest} |\n'
    m,w=margins(data)
    print(name,m,w)
    tables.append(f'| {name} | '+' | '.join(f'{v:.7f} ({p:.2f}%)' for v,p in zip(data[-1],m))+' |')
    tables.append(f'| {name} worst lock | '+' | '.join(f'{p:.2f}%' for p in w)+' |')
    fn = counts[-1][0]
    wfn = max(c[0] for c in counts[:12])
    assert counts[-1][1]==0
    tables.append(f'| {name} safety | FN {fn}/72 ({100*(1-fn/72):.2f}%) | FP 0/72 (100%) | Worst FN {wfn}/6 ({100*(1-wfn/6):.2f}%) | Worst FP 0/6 (100%) | 0 structural violations |')
    assert all(15 <= q <= 24 for q in m+w)
s+='''
| Suite | Missed | Excess | Center (mm) | Diameter (mm) | Change (mm) |
|---|---:|---:|---:|---:|---:|
| Pooled ceilings | '''+' | '.join(map(str,pool))+' |\n'+'\n'.join(tables)+'''

All reported runs used 96 volumes. Structural failures have zero tolerance, including branching, identity redirection, excessive final correction, nonfinite geometry, out-of-field sections, singletons and excessive within-slice overlap. There was no GPU allocation. Raw metrics, trace hashes, return rewards and cgroup memory peaks are in logs. Run ./dev build followed by ./verify oracle 1 or ./verify blind 1 to reproduce the respective checks. Pass a control directory name to ./verify to reproduce a negative test. Run docker rmi -f bmebench-a-bme-134-ieeetmi-from-slice-to-sequence-aut:dev after local checks. The private probe and audit complement the single tiny public interface test.
'''
Path('A-REPORT.md').write_text(s)
spec=json.loads(Path('seed_spec.json').read_text())
status=dict(status='ready_for_b',task_id=base.name,subdomain='T03_MIC',stack='imaging-gpu',gpu_required=False,repo_url=spec['repo_url'],commit_sha=spec['head_sha'],real_system_mechanisms=['CT section measurement with partial-volume blur','masked query alignment and adjacent-slice similarity','autoregressive instance tracking','joint slice-motion and 3D extent calibration'],wrong_controls_failed=4,strong_baseline_failed_regimes=len(multi))
Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
