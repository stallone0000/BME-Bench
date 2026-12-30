from pathlib import Path
import ast,hashlib,json,math,re,statistics
from measure import measures
here=Path(__file__).resolve().parent
a=here.parent
task=a.parents[1]/'tasks'/a.name
E=task/'environment'
def verify_manifest(base,file):
    for line in (here/file).read_text().splitlines():
        h,name=line.split()
        assert hashlib.sha256((base/name).read_bytes()).hexdigest()==h,name
verify_manifest(task,'locked.sha256')
verify_manifest(E,'fixed')
verify_manifest(task/'tests','dev.sha256')
verify_manifest(here/'fresh','fresh.sha256')
assert (here/'pre-validation.fixed').read_text().splitlines()[:-1]==(here/'fixed').read_text().splitlines()
assert (here/'pre-validation.fixed').read_text().splitlines()[-1] in (here/'fixed').read_text().splitlines()
spec={}
for node in ast.parse((task/'tests/grade.py').read_text()).body:
    if isinstance(node,ast.Assign) and getattr(node.targets[0],'id','') in ('axes','single','limits','families'):
        spec[node.targets[0].id]=ast.literal_eval(node.value)
limits=spec['single']+[spec['limits']]
public=[list(map(float,r.split('|')[2:8])) for r in (E/'CONTRACT.md').read_text().splitlines() if re.match(r'^\| (?:Pooled|36|44|53|62|71|80) \|',r)]
assert public[1:]+public[:1]==limits
def panel(path):
    events=[]
    critical=[]
    for i in range(12):
        d=json.loads((path/f'{i}.json').read_text())
        n=int(d['replay'].split()[2])
        assert n==[36,44,53,62,71,80][i%6]
        T=int(d['fit'].split()[2])
        assert T==len(d['bank'])==len(d['phase'])==48+4*(i//4)
        assert all(.02<=x<=.48 for x in d['phase'])
        bits=''.join(map(str,d['bank']))
        runs=re.findall('0+|1+',bits)
        assert sum(map(len,runs))==T and all(3<=len(r)<=8 for r in runs)
        widths=[3]*4+[.62]*2+[.8]*2+[.335]*2
        for k,(x,y,z) in enumerate(zip(d['cal'],d['target'],widths)):
            assert abs(abs(x-y)/z-(.8+.085*(i%6))*(.014 if k<6 else .0035))<1e-10
        samples=list(map(float,d['fit'].split()))[-T*84:]
        for t in range(T):
            row=samples[t*84:t*84+84]
            assert row[12:].count(-999)==3*(15+(t+i)%5)
            assert any(0<=t+lag<T and samples[84*(t+lag)+6*j]!=-999 for j,lag in enumerate((i%5-2,2-i%5)))
        for key in ['mid','truth']:
            x=d[key]
            assert len(x)==2+87*n+512*12 and all(map(math.isfinite,x))
            assert .65<=x[0]<=1<=x[1]<=1.45
            q=x[2+84*n:2+87*n]
            paid=0
            dt=float(d['replay'].split()[4])
            count=slack=0
            for k in range(n):
                u,v,new=q[3*k:3*k+3]
                assert new>=paid and min(u,v)>=0
                assert abs(new-max(paid,((u+v)/dt-85)/120))<1e-6
                count+=new>paid
                slack+=min(u,v)==0
                paid=new
            if key=='truth':
                events.append((count,slack,paid,len(runs)-1))
                critical.extend(x[:2])
    print(path.name,'yield/slack/payout/switches min/max',[(min(z),max(z)) for z in zip(*events)],'J',min(critical),max(critical))
    return events
def read(suite,name):
    p=here/(suite+'-results')/name
    log=p.with_suffix('.log').read_text()
    data=json.loads(p.with_suffix('.json').read_text())
    elapsed=int(re.search('elapsed_ns (\\d+)',log)[1])/1e9
    peak=int(re.search('peak_bytes (\\d+)',log)[1])
    reward=float(re.search('reward ([0-9.]+)',log)[1])
    failures=[k for k in spec['families'] if data['families'][k]['fail']]
    print(suite,name,reward,data['counts'],elapsed,peak,failures)
    assert reward==float(name.startswith('oracle'))
    assert data['counts']['total']==91 and data['families']['build']['pass']==1
    if name.startswith('oracle'):
        assert elapsed<145 and data['counts']['pass']==91
        assert all(x['ratio']<=1 for x in data['cases'] if x['name'].startswith('mid-'))
        for j in range(6):
            values=[data['cases'][2+i*7+j] for i in range(12)]
            assert all(v['limit']==limits[i%6][j] for i,v in enumerate(values))
            assert abs(statistics.mean(v['value'] for v in values)-data['cases'][j-6]['value'])<1e-12
    elif name=='strong_competent_baseline':
        assert len(failures)>=4
        assert all('error' not in x and (not x['name'].startswith('mid-') or x['pass']) for x in data['cases'])
    elif name=='r0_winner':
        assert all('exit 43' in x.get('error','') for x in data['cases'] if x['name'].startswith('mid-'))
    return data['cases']
if __name__=='__main__':
    for path in [here/'dev',here/'fresh']:panel(path)
    assert json.loads((here/'reconstructed.json').read_text())['counts']['pass']==91
    for suite in ['final','fresh']:
        values=measures(here/(suite+'-results')/'oracle1.json')
        margins=[[100*(1-v/u) for v,u in zip(row,b)] for row,b in zip(values,limits)]
        print(suite,'margin range',min(map(min,margins)),max(map(max,margins)))
        for r in margins:print(' '.join('%6.2f'%v for v in r))
        assert all(15<=v<=24 for row in margins for v in row)
        assert read(suite,'oracle1')==read(suite,'oracle2')
    for name in ['r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop','winner_new_physics']:read('final',name)
    print('PASS')
