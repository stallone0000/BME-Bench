from pathlib import Path
import json, re,sys
w=Path(__file__).resolve().parent
ctrl=w.parent/'a-controls'
def data(name,label):
    path=ctrl/name/label
    r=json.loads((path/'results.json').read_text())
    s=(path/'run.log').read_text()
    numeric=[x for x in r['cases'] if 'ceiling' in x]
    score=numeric[-6:]+[max(numeric[:-6][j::6],key=lambda x:x['value']) for j in range(6)]
    fail=sorted(set(x['family'] for x in numeric[:-6] if not x['pass']))
    sec=float(re.search('verifier_nanoseconds (\\d+)',s)[1])*1e-9
    print('|',name,label,'|', (path/'reward.txt').read_text().strip(),'|',r['counts']['pass'],'|',r['counts']['fail'],'|',len(fail),'|',round(r['stats']['worker_sec'],2),'|',round(sec,2),'|',r['stats']['peak_kib'],'|')
    return score
print('| Implementation and sweep | Reward | Pass | Fail | Regimes with numerical failures | Worker s | Total s | Peak KiB |')
print('|---|---:|---:|---:|---:|---:|---:|---:|')
dev=data('oracle','dev')
fresh=data('oracle','blind')
for label in ('fresh','unseen','holdout','qualification','postfreeze','independent'): data('oracle',label)
for label in ('dev','postfreeze','fresh','unseen','holdout','qualification','blind','independent'): data('oracle',label+'-repeat')
for name in ('r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop','shared_recovery'): data(name,'dev')
print('''
## Binding errors

For each axis the regime entry is the largest of its six regime checks. Each percentage equals 100 × (1 − value / ceiling). Hard interface and physical predicates have no percentage margin. Exact values and easier regimes are in the receipts.

| Scope | Axis | Ceiling | Development | Margin | Validation | Margin |
|---|---|---:|---:|---:|---:|---:|''')
for i,(x,y) in enumerate(zip(dev,fresh)):
    print('|', 'Pooled' if i<6 else 'Worst regime','|',x['name'].split('/')[-1],'|',x['ceiling'],'|', ' | '.join('%.8f | %.2f%%'%(v['value'],100*(1-v['value']/v['ceiling'])) for v in (x,y)),'|')
print('''
### Range across all sweeps

The margin on each binding limit uses the largest observed error on that limit across all eight sweeps. The right column reports the extra room on the easiest sweep. No intermediate results are rounded in the checks.

| Scope | Axis | Largest observed error | Binding margin | Easiest sweep margin |
|---|---|---:|---:|---:|''')
allrows=[]
for label in ('dev','postfreeze','fresh','unseen','holdout','qualification','blind','independent'):
    numeric=[x for x in json.loads((ctrl/'oracle'/label/'results.json').read_text())['cases'] if 'ceiling' in x]
    allrows.append(numeric[-6:]+[max(numeric[:-6][j::6],key=lambda x:x['value']) for j in range(6)])
for i,series in enumerate(zip(*allrows)):
    h=[100*(1-x['value']/x['ceiling']) for x in series]
    print('|', 'Pooled' if i<6 else 'Worst regime','|',series[0]['name'].split('/')[-1], '| %.8f | %.2f%% | %.2f%% |'%(max(x['value'] for x in series),min(h),max(h)))
