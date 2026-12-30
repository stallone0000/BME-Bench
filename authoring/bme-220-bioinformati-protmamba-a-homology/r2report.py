from pathlib import Path
import json,ast,re,hashlib,sys
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
r=a/'r2'
id=a.name
seed=json.loads((a/'seed_spec.json').read_text())
v=(t/'tests/verify_hidden.py').read_text()
s,f=[ast.literal_eval(re.search(name+' = (\\{[^}]+\\})',v)[1]) for name in ['SUITE_CEILINGS','FAMILY_CEILINGS']]
axes=list(s)
for k in axes:
 line=next(x for x in (t/'environment/CONTRACT.md').read_text().splitlines() if x.startswith('| '+k.title()+' |'))
 assert list(map(float,line.split('|')[-3:-1]))==[s[k],f[k]]
def data(n):return json.loads((r/n/'results.json').read_text())
def rows(d):return [c['metrics'] for c in d['cases'] if 'switch' in c.get('metrics',{}) and 'N' in c['metrics']]
def peak(n):return int((r/n/'log').read_text().strip().splitlines()[-1])/2**20
def measures(d):
 return [d['summary']['suite_means'],{k:max(x[k] for x in rows(d)) for k in axes+['excursion']}]
def hashes(d):return d['summary']['archive_sha256']
def margins(d):
 avg,mx=measures(d)
 return {**{k+' suite':100*(1-avg[k]/s[k]) for k in s},**{k+' max':100*(1-mx[k]/f[k]) for k in s},'excursion':100*(1-mx['excursion']/1.56)}
def table(head,lines):
 return '\n'.join(['| '+' | '.join(map(str,x))+' |' for x in [head,['---']*len(head),*lines]])
d1=data('dev-1')
d2=data('stress-1')
limits={**{k+' suite':v for k,v in s.items()},**{k+' max':v for k,v in f.items()},'excursion':1.56}
def actual(d):
 avg,mx=measures(d)
 return list(avg.values())+list(mx.values())
tab=[]
for i,(label,lim) in enumerate(limits.items()):
 row=[label,lim]
 for d in [d1,d2]:
  m=margins(d)[label]
  assert 15<=m<=24,(label,m)
  row+=[f'{actual(d)[i]:.8f}',f'{m:.2f}%']
 tab.append(row)
print(table(['Lock','Limit','Development','Margin','Fresh','Margin'],tab))
if 'partial' in sys.argv: sys.exit()
out=[]
for prefix in ['dev','stress']:
 x=data(prefix+'-1')
 for num in ('1','2'):
  n=prefix+'-'+num
  d=data(n)
  assert d['counts']==dict(total=76,**{'pass':76,'fail':0}) and d['reward']==1.
  assert len(hashes(x))==12 and hashes(x)==hashes(d) and rows(x)==rows(d)
  assert d['elapsed_sec']<120 and peak(n)<=3072
  out.append([n,'76/76','1.0',d['elapsed_sec'],f"{d['summary']['peak_rss_kib']/1024:.2f}",f'{peak(n):.2f}',f"{580/d['elapsed_sec']:.2f}×"])
assert not set(hashes(d1).values()) & set(hashes(d2).values())
old=data('r1-reproduction')
assert old['reward']==1 and old['counts']['pass']==76
assert old['summary']['suite_means']==json.loads((a/'b-controls/r1/ctrl5c_plain_coupled_beam_W512_results.json').read_text())['summary']['suite_means']
for k in ['switch','shared','moved','handoff']:
 assert old['summary']['suite_means'][k]==data('plain512')['summary']['suite_means'][k]
assert hashes(d1)==hashes(data('r2_bypass'))
assert set(c['family'] for c in data('r2_bypass')['cases'] if not c['pass'])=={'F3_integration_anti_bypass'}
controls=['nop','r2_bypass','decoupled_or_static','plain256','plain256c18','plain512']+['tuned'+w+tune for tune in 'abc' for w in ('256','512')]+['strong_competent_baseline','wide1024','two_step']
ctab=[];proof={};failed={}
for n in controls:
 d=data(n)
 assert d['reward']==0 and peak(n)<3072
 avg=d.get('summary',{}).get('suite_means',{})
 failures=[];family=[]
 if avg:
  failures=[k for k in axes if avg[k]>s[k]]
  for reg,mx in d['summary']['regime_maxes'].items():
   family.append([k for k in axes if mx[k]>f[k]])
 failed[n]=sum(len(row)>=2 for row in family)
 proof[n]=dict(reward=d['reward'],checks=d['counts'],suite_failed=failures,regime_failed=family,families_failing_two=sum(sum(x[k]>f[k] for k in axes)>=2 for x in rows(d)))
 if n.startswith(('plain','tuned','strong','wide')):
  assert failed[n]==4 and len(failures)>=2,n
 ctab.append([n,'0.0',f"{d['counts']['pass']}/{d['counts']['total']}",d['elapsed_sec'],*[f'{avg[k]:.7f}' if avg else '–' for k in axes],', '.join(failures) or '–',f'{failed[n]}/4' if avg else '–'])
(r/'controls.json').write_text(json.dumps(proof,indent=2)+'\n')
def stats(d):
 x=rows(d)
 return f"{int(min(v['N'] for v in x))}–{int(max(v['N'] for v in x))} tokens, {100*min(v['moved_density'] for v in x):.2f}%–{100*max(v['moved_density'] for v in x):.2f}% moved, mean {100*d['summary']['suite_mean_moved_density']:.3f}%"
def rounded(d):return {k:round(v,3) for k,v in margins(d).items()}
body=(a/'r2notes.md').read_text()
for key,val in {
 'DEV':stats(d1),'STRESS':stats(d2),
 'MARGINS':table(['Lock','Limit','Development','Margin','Fresh','Margin'],tab),
 'CHECKS':table(['Run','Checks','Reward','Seconds','RSS MiB','Cgroup MiB','580 s ratio'],out),
 'CONTROLS':table(['Control','Reward','Checks','Seconds',*axes,'Failed suite axes','Regimes ≥2'],ctab),
 'STRONG':table(['Regime',*axes],[[reg,*[f'{m[k]:.7f}' for k in axes]] for reg,m in data('strong_competent_baseline')['summary']['regime_maxes'].items()]),
 'NUMBER':str(len(controls))
 }.items():body=body.replace('@'+key+'@',val)
assert not re.search('@[A-Z]+@',body)
(a/'A-REPORT.md').write_text(body)
status=dict(status='ready_for_b',task_id=id,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],round=2,
 real_system_mechanisms=['Unaligned homolog tokenization and span relocation with restored coordinates','Concatenated token and position embeddings','Two-precision archive with coupled causal replay','Staggered cached readouts, checkpoint continuity and cross-chain handoff'],
 wrong_controls_failed=len(controls),strong_baseline_failed_regimes=failed['strong_competent_baseline'],control_rewards={k:v['reward'] for k,v in proof.items()},oracle_runs=[dict(zip(('suite_run','checks','reward','elapsed_sec','peak_rss_mib','cgroup_peak_mib','time_ratio'),(row[0],row[1],float(row[2]),row[3],float(row[4]),float(row[5]),float(row[6][:-1])))) for row in out],headroom_percent={'dev':rounded(d1),'unseen':rounded(d2)},anonymity_clean=True,archive_repeatability_verified=True)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2,ensure_ascii=False)+'\n')
