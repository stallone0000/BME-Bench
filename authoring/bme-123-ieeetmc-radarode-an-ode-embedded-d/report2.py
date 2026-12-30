from pathlib import Path
import json,re
a=Path(__file__).resolve().parent
r=a/'round2'
def read(name):
    d=r/name
    data=json.loads((d/'results.json').read_text())
    cases=data['cases']
    metrics={}
    for c in cases:
        if 'value' in c:
            metrics.setdefault(c['family'],[]).append((c['value'],c['limit']))
    guards=[c['guards'] for c in cases if 'guards' in c]
    log=(d/'run.log').read_text() if (d/'run.log').exists() else ''
    return data['counts'],metrics,guards,log,float((d/'reward.txt').read_text())
def margins(row):
    return [100*(1-v/b) for v,b in row]
def fmt(xs):
    return ' | '.join(f'{v:.6g}' for v in xs)
def summary():
    print('## Oracle measurements\n')
    print('| Suite | Regime | R ms | RR ms | T ms | ECG mV | Cycle mV | Margins in same order (%) |')
    print('|---|---|---:|---:|---:|---:|---:|---|')
    runs=[]
    for suite in ['dev','fresh']:
        for i in (1,2):
            key=f'{suite}-oracle-{i}'
            counts,metrics,guards,log,reward=read(key)
            assert reward==1 and counts['pass']==174
            if i==1: first=(metrics,guards)
            else: assert first==(metrics,guards)
            sec=float(re.search(r'total_verifier_s ([.0-9]+)',log)[1])
            peak=int(re.search(r'cgroup_peak_bytes (\d+)',log)[1])
            runs.append((key,sec,peak,600/sec))
        worst=[max(col) for col in zip(*(v for f,v in metrics.items() if f!='pooled'))]
        for f,row in list(metrics.items())+[('worst by axis',worst)]:
            m=margins(row)
            assert min(m)>=15
            print('|',suite,'|',f,'|',fmt([v for v,b in row]),'|',', '.join(f'{x:.2f}' for x in m),'|')
        print('|',suite,'| pooled caps |',fmt([b for v,b in metrics['pooled']]),'| |')
        print('|',suite,'| regime caps |',fmt([b for v,b in worst]),'| |')
    print('\n| Run | Seconds | Peak bytes | Timeout multiple |\n|---|---:|---:|---:|')
    for key,sec,peak,ratio in runs:
        print(f'| {key} | {sec} | {peak} | {ratio:.2f} |')
    print('\n| Suite | Largest R error | Minimum RR | Min peak ratio | Max peak ratio | Margins (%) |\n|---|---:|---:|---:|---:|---|')
    for suite in ['dev','fresh']:
        g=read(suite+'-oracle-1')[2]
        x,y,z,w=[op(col) for op,col in zip([max,min,min,max],zip(*g))]
        print('|',suite,'|',fmt([x,y,z,w]),'|',', '.join(f'{v*100:.2f}' for v in [1-x/16,y/450-1,1-(1-z)/.16,1-(w-1)/.16]),'|')
    print('\n## Mechanical controls\n')
    print('| Submission | Passed | Failed | Regimes missing two or more error caps | Reward |\n|---|---:|---:|---:|---:|')
    for name in ['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']:
        c,m,g,l,reward=read('dev-'+name+'-1')
        n=sum(sum(v>b for v,b in row)>=2 for f,row in m.items() if f!='pooled')
        assert reward==0
        print('|',name,'|',c['pass'],'|',c['fail'],'|',n if m else 'execution stopped','|',reward,'|')
    assert n>=4
    print('\n| Unclipped | R ms | RR ms | T ms | ECG mV | Cycle mV | Failed axes |\n|---|---:|---:|---:|---:|---:|---:|')
    for f,row in m.items():
        print('|',f,'|',fmt([v for v,b in row]),'|',sum(v>b for v,b in row),'|')
if __name__=='__main__': summary()
