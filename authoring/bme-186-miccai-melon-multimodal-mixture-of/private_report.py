"""Check logs and write the mechanical sections of the private handoff."""
from pathlib import Path
import json, ast, re, subprocess
r = Path('runs')
task = Path('../../tasks')/Path.cwd().name
judge = (task/'tests/judge.py').read_text()
pool,worst = [ast.literal_eval(s) for s in re.findall(r'^(?:POOL|WORST) = np.array\((.+)\)$',judge,re.M)]
names = ['Quiet','Movement','Loss','Features','Spectrum','Scores']
def load(f):
    txt = (r/f).read_text()
    rows = [list(map(float,x.split()[2:])) for x in txt.splitlines() if x.startswith('regime ')]
    def vec(name):
        match = re.search('^'+name+' (.+)$',txt,re.M)
        return list(map(float,match[1].split())) if match else []
    avg,peak = vec('average'),vec('maximum')
    reward = txt.splitlines()[-2]
    if len(rows)==12:
        assert peak==[max(col) for col in zip(*rows)]
        assert all(abs(s-sum(col)/12)<1e-12 for s,col in zip(avg,zip(*rows)))
        assert (reward=='1.0')==all(t<=u for t,u in zip(avg+peak,pool+worst))
    return rows,avg,peak,reward

def wall(f):
    start,end = subprocess.check_output(['stat','-c','%W %Y',r/f],text=True).split()
    return int(end)-int(start)+1

def log(f):
    txt = (r/f).read_text()
    t = float(re.search('^seconds (.+)',txt,re.M)[1])
    mem = int(txt.splitlines()[-1])/2**30
    return f'|{f}|1.0|{t:.2f}|{wall(f)}|{mem:.3f}|'
runs = ['dev1','dev2','stress1','stress2']
for f in runs:
    assert load(f)[3]=='1.0' and wall(f)<=120
for i in ('dev','stress'):
    assert load(i+'1')==load(i+'2')
out = [Path('report_intro.md').read_text()]
out += ['## Repeatability and cost','',
        'Wall is a conservative Docker invocation upper bound in seconds from fresh redirected log creation through last write, rounding out by one second. Judge time begins after parent imports. Peak is cgroup memory. CUDA is hidden and no GPU is requested. The 600 s timeout provides at least %.1f× the slowest invocation.'%(600/max(map(wall,runs))),'',
        '|Run|Reward|Judge s|Wall s ≤|Peak GiB|','|---|---:|---:|---:|---:|',*map(log,runs),'',
        'The 72 individual values match exactly within each pair, as do all pooled and worst values. The structural gates are binary. Both runs on each suite passed frozen source integrity, required calls, float64 shapes and finiteness, waveform norm, restoration identity, both view tolerances and frozen score identity and tolerance. No slack percentage applies to an exact check.','',
        '## Quantitative gates','',
        'Headroom is 100 × (limit − error) / limit. Maximum refers to the largest of the twelve per-shift errors for that axis. Only displayed values are rounded.','',
        '|Gate|Limit|Dev|Room|Unseen|Room|','|---|---:|---:|---:|---:|---:|']
for idx,label,limits in ((1,'Mean',pool),(2,'Max',worst)):
    for name,lim,a,b in zip(names,limits,load('dev1')[idx],load('stress1')[idx]):
        x,y = [100*(1-z/lim) for z in (a,b)]
        assert min(x,y)>=15 and max(x,y)<=24,(name,x,y)
        out.append(f'|{label} {name}|{lim}|{a:.8g}|{x:.2f}%|{b:.8g}|{y:.2f}%|')
out+=['','## Negative controls','',
      'Each control used a fresh copy of the same image and the unmodified development verifier. Numeric columns below are equal-weight means. A dash denotes rejection before the full suite could be scored.','',
      '|Control|Reward|Quiet|Movement|Loss|Features|Spectrum|Scores|','|---|---:|---:|---:|---:|---:|---:|---:|']
details=[]
for f in ['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','adaptive_spline']:
    rows,avg,_,reward = load(f)
    assert reward=='0.0'
    out.append('|'+f+'|0.0|'+'|'.join([f'{v:.8g}' for v in avg] or ['–']*6)+'|')
    if not avg: continue
    failures={i:[key for key,v,lim in zip(names,row,worst) if v>lim] for i,row in enumerate(rows)}
    count=sum(len(v)>=2 for v in failures.values())
    if f=='strong_competent_baseline':
        assert count>=4 and sum(z>u for z,u in zip(avg,pool))>=2
        strong_count=count
    details+=['',f'### {f}','','Pooled failures include '+', '.join(key for key,v,l in zip(names,avg,pool) if v>l)+f'. {count} regimes exceed two or more individual limits.','',
        '|Regime (zero based)|Individual limits exceeded|','|---|---|']
    for i,v in failures.items():
        details.append(f'|{i}|{", ".join(v) or "None"}|')
out+=details+['','Exact unrounded diagnostics and cgroup peaks are retained under `runs/`. The controls establish discrimination on these implementations. No blind frontier-model trial was performed.']
Path('A-REPORT.md').write_text('\n'.join(out)+'\n')
s=json.loads(Path('seed_spec.json').read_text())
status=dict(status='ready_for_b',task_id=s['task_id'],subdomain=s['subdomain'],stack=s['stack'],gpu_required=False,repo_url=s['repo_url'],commit_sha=s['head_sha'],real_system_mechanisms=['paired triaxial accelerometry and drifting nonlinear mechanical pickup','transient rejection and packet recovery with motion covariance','overlapping magnitude, signed elevation and cadence features','log power images, sparse and shared experts and whole-shift attention'],wrong_controls_failed=5,strong_baseline_failed_regimes=strong_count)
Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
