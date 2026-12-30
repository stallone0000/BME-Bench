from pathlib import Path
import json
def read(n):
 s=Path('revised/'+('' if n=='oracle_before' else 'final/')+n+'.log').read_text()
 d=json.JSONDecoder().raw_decode(s.split('RESULT\n')[1])[0]
 d.update(duration=int(s.split('verifier_nanoseconds ')[1].split()[0])/1e9,reward=float(s.splitlines()[-2]),memory=int(s.splitlines()[-1]))
 return d
out=[]
p=out.append
runs={}
for name in ['dev','fresh','validation','blind']:
 d,e=[read(f'oracle_{name}_{i}') for i in (1,2)]
 assert d['cases']==e['cases'] and d['families']==e['families'] and d['reward']==e['reward']==1
 runs[name]=d,e
p('## Docker verification\n')
p('|Suite |Run |Checks passed |Reward |Verifier seconds |Container peak MiB |')
p('|---|---|---|---|---|---|')
for n,pair in runs.items():
 for i,d in enumerate(pair,1):
  p(f"|{n}|{i}|{d['counts']['pass']}/51|{d['reward']}|{d['duration']:.3f}|{d['memory']/2**20:.2f}|")
p(f"\nThe 600 s timeout covers {600/max(d['duration'] for pair in runs.values() for d in pair):.1f} times the slowest verification. All case and family records match exactly within each pair.\n")
p('## Headroom\n')
p('Each entry gives error and 100 × (1 − error / ceiling). Regime rows take the largest of 12 means. Physical checks take the largest of 36 clip maxima. All decisions use full precision.\n')
p('|Scope |Metric |Limit |Dev |Fresh |Validation |Blind |')
p('|---|---|---|---|---|---|---|')
for scope,limits in [('pool',[.130,.263,.1445,.170,.0945]),('regime',[.190,.490,.330,.200,.300]),('clip',[.9,2.45,2,1.3])]:
 keys='peak_rate amplitude change peak_map' if scope=='clip' else 'wave slope rate representation map'
 for k,b in zip(keys.split(),limits):
  row=f'|{scope}|{k}|{b}|'
  for d,e in runs.values():
   fam=d['families']
   if scope=='pool': x=fam['pooled']['mean'][k]
   elif scope=='regime': x=max(v['mean'][k] for n,v in fam.items() if n!='pooled')
   else: x=max(c['errors'][k] for c in d['cases'] if 'errors' in c)
   assert x<=.85*b,(scope,k,x,b)
   row+=f'{x:.7f} ({100*(1-x/b):.2f}%)|'
  p(row)
p('\n## Reported defects\n')
p('|Check |Original |Repaired |Original limit |')
p('|---|---|---|---|')
for n,k,b in [('dropout/0','peak_map',1.3),('slow','rate',.33),('pooled','rate',.25),('correlated/2','peak_rate',.9)]:
 def value(d):
  if '/' in n:return next(c['errors'][k] for c in d['cases'] if c['name']==n)
  return d['families'][n]['mean'][k]
 p(f"|{n} {k}|{value(read('oracle_before')):.9f}|{value(runs['dev'][0]):.9f}|{b}|")
p('\n## Controls on the shipping suite\n')
p('|Control |Reward |Passed |Failed |Failed regimes |Pooled violations |')
p('|---|---|---|---|---|---|')
for n in ['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','alternating']:
 d=read(n)
 assert d['reward']==0
 f=d['families']
 bad=sum(not v['passed'] for name,v in f.items() if name!='pooled')
 failures=', '.join(d['cases'][-1]['failed']) if f else 'interface'
 p(f"|{n}|0.0|{d['counts']['pass']}|{d['counts']['fail']}|{bad if f else 'early exit'}|{failures}|")
d=read('strong_competent_baseline')
p('\nThe strong control fits passive quadratic surfaces, rejects outliers, estimates regional color coupling and rank-one consensus, then fits a persistence-aware chirp with variable phase, amplitude and harmonics by robust nonlinear least squares. Its regime mean failures follow.\n')
for c in d['cases'][-13:-1]:
 p('- '+c['name']+' exceeded '+', '.join(c['failed']))
p('\nBoth the untouched starter and the separate video estimator fail at the missing method interface. The static control uses bandpass filtering and median pooling. The additional alternating solver is the prior independent implementation.\n')
Path('A-REPORT.md').write_text(Path('revised/intro.md').read_text()+'\n'.join(out))
