import sys,json,ast,re
from pathlib import Path
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
s=json.loads((a/'seed_spec.json').read_text())
v=(t/'tests/verify.py').read_text()

blind=(a/'measure_blind/verify.py').read_text()
assert re.sub('for seed in .*','',v)==re.sub('for seed in .*','',blind)

def parsed(s,key):
    return ast.literal_eval(next(line for line in s.splitlines() if line.startswith(key)).split('=',1)[1])
mean=parsed(v,'LIMIT=')
worst=parsed(v,'WORST=')
names=parsed(v,'NAMES=')
def load(k):
    log=(a/'release'/k).read_text().splitlines()
    rows=[list(map(float,line.split()[2:])) for line in log[1:13]]
    assert len(rows)==12 and all(len(r)==5 for r in rows)
    return dict(rows=rows,avg=list(map(float,log[13].split()[1:])),peak=list(map(float,log[14].split()[1:])),sec=float(log[15].split()[1]),reward=float(log[16]),mem=int(log[17]),n=sum(int(line.split()[1]) for line in log[1:13]))
runs=['dev1','dev2','measure_blind1','measure_blind2']
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
out={k:load(k) for k in runs+controls}
d=out['dev1']
f1=out['measure_blind1']
for first,second in [('dev1','dev2'),('measure_blind1','measure_blind2')]:
    for key in ['rows','avg','peak','n']:
        assert out[first][key]==out[second][key]
assert all(out[k]['reward']==1 and out[k]['sec']<=120 for k in runs)
assert all(out[k]['reward']==0 for k in controls)
assert all(z['mem']<=3*1024**3 for z in out.values())
lines=[(a/'description.md').read_text().strip()]
def section(title):
    lines.append('\n## '+title+'\n')
def table(labels):
    lines.extend(['| '+' | '.join(labels)+' |','|'+'---|'*len(labels)])
def row(*values): lines.append('| '+' | '.join(map(str,values))+' |')
section('Reference measurements')
table(['Run','Reads','Seconds','600 s / elapsed','Peak MiB','Reward'])
for k in runs:
    z=out[k]
    row(k,z['n'],round(z['sec'],2),round(600/z['sec'],2),round(z['mem']/1048576,2),z['reward'])
lines.append('\nAll twelve reported metric vectors and the unrounded maxima and displayed aggregates repeated within each suite. Both runs on each suite satisfy all structural constraints. Headroom is 100 × (ceiling − loss) / ceiling. The regime row uses the maximum of the twelve values, separately for each metric.')
margins=[]
for key,limits,title in [('avg',mean,'Aggregate gates'),('peak',worst,'Worst regime gates')]:
    section(title)
    table(['Loss','Ceiling','Dev','Margin','Stress','Margin'])
    for i,name in enumerate(names):
        l=limits[i]
        vals=[]
        for z in (d,f1):
            x=z[key][i]
            pct=100*(1-x/l)
            margins.append(pct)
            vals.extend([f'{x:.8f}',f'{pct:.2f}%'])
        row(name,l,*vals)
section('Reference losses by regime')
table(['Suite','Regime',*names])
for suite,z in [('dev',d),('stress',f1)]:
    for i,r in enumerate(z['rows']):
        row(suite,i,*r)
section('Negative controls')
table(['Control',*names,'Failed aggregates','Regimes failing ≥2 caps','Reward'])
def failed(values,limits):return sum(x>l for x,l in zip(values,limits))
for k in controls:
    z=out[k]
    count=sum(failed(r,worst)>=2 for r in z['rows'])
    row(k,*z['avg'],failed(z['avg'],mean),count,z['reward'])
assert count>=4
section('Strong baseline by regime')
table(['Index',*names,'Failed caps'])
for i,r in enumerate(out[controls[-1]]['rows']):
    row(i,*r,failed(r,worst))
section('Phantom shifts')
lines.append('The tables below use zero-based regime indices. Probabilities are nominal before end and read quality scaling. Copy spectra 0, 1 and 2 denote standard, singleton-enriched and high-amplification panels.')
table(['Index','Substitution','Insertion','Deletion','Prefix loss','Shortened insert','Dominant gene','Copy spectrum'])
for i,values in enumerate(ast.literal_eval((t/'tests/phantom.py').read_text().split('REGIMES=')[1].split('def panel')[0].strip())):
    row(i,*values)
(a/'A-REPORT.md').write_text('\n'.join(lines)+'\n')
print('margins',min(margins),max(margins))
assert min(margins)>=15 and max(margins)<=24
status=dict(status='ready_for_b',task_id=s['task_id'],subdomain=s['subdomain'],stack=s['stack'],gpu_required=False,repo_url=s['repo_url'],commit_sha=s['head_sha'],real_system_mechanisms=['strand-aware split spatial tag localization','quality-weighted indel and UMI boundary inference','gene-constrained PCR family reconstruction','splice-supported representative selection'],wrong_controls_failed=4,strong_baseline_failed_regimes=count)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
