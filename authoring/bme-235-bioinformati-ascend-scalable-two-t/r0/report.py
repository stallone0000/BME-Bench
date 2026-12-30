from pathlib import Path
import re,json
a=Path(__file__).resolve().parent
oracle=['dev1','dev2','unseen1','unseen2','holdout1','holdout2']
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','adjusted_profile']
data={n:(a/'final'/f'{n}.log').read_text() for n in oracle+controls}
pool=[0.172, 0.231, 0.518, 0.512, 0.343]
cell=[0.256, 0.291, 0.64, 0.628, 0.439]
names=['Missed ancestry','False ancestry','Direct error','Response error','Indirect F1 loss']
def values(n,key):
 return list(map(float,re.search('^'+key+r' +(.+)$',data[n],re.M)[1].split()))
def metrics(n):
 return [values(n,'regime%02d'%i) for i in range(1,13)]
def fails(n):
 return [sum(x>c for x,c in zip(row,cell)) for row in metrics(n)]
def runtime(n):
 return float(data[n].split('elapsed')[1].split()[2])
def peak(n):
 return int(data[n].split('peak=')[1])/2**20
for n in oracle+controls:
 assert 'Error' not in data[n] and 'Execution halted' not in data[n]
 assert 'engine.R: OK' in data[n]
 assert ('reward=1.0' if n in oracle else 'reward=0.0') in data[n]
 assert peak(n)<3072
for x,y in zip(oracle[::2],oracle[1::2]):
 assert metrics(x)==metrics(y) and values(x,'pooled')==values(y,'pooled')
assert max(map(runtime,oracle))<=120
head=(a/'architecture.md').read_text()
out=[head,'','## Reference calibration','',
 'All five axes are losses. Headroom is 100 × (ceiling − observation) / ceiling. Worst means the largest of twelve regime losses separately on each axis. Logs retain eight significant digits. The verifier uses unrounded scores.','',
 '| Scope | Loss | Limit | Development | Margin | Independent | Margin | Held out | Margin |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
for key,limits in [('pooled',pool),('worst',cell)]:
 for i,c in enumerate(limits):
  v=[values(n,key)[i] for n in oracle[::2]]
  h=[100*(1-x/c) for x in v]
  print(key,names[i],h)
  out.append(f'| {key} | {names[i]} | {c:.3f} | {v[0]:.7f} | {h[0]:.2f}% | {v[1]:.7f} | {h[1]:.2f}% | {v[2]:.7f} | {h[2]:.2f}% |')
  assert min(h[:2])>=15 and max(h[:2])<=24
  if key=="pooled": assert min(h)>=15 and max(h)<=24
out+=['','Each run met the discrete checks on 1,728/1,728 systems. There were zero schema, tier, mask, graph cycle, out-of-range or parent-cap violations and zero failed regimes. These are hard invariants with no tolerance.','',
      '| Fresh container | Reward | Elapsed s | Timeout factor | Cgroup peak MiB |','|---|---:|---:|---:|---:|']
for n in oracle:
 out.append(f'| {n} | 1.0 | {runtime(n):.3f} | {600/runtime(n):.2f}× | {peak(n):.1f} |')
out+=['','Elapsed times cover the R verifier including generation, worker, replay and scoring. Memory is the entire container peak including compilation. Time is reported for capacity only. CPU only, no device memory.','',
 '## Controls','',
 '| Implementation | Reward | Miss | False | Direct | Response | Indirect | Regimes failing | ≥2 limits |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for n in controls:
 f=fails(n)
 out.append('| '+n+' | 0.0 | '+' | '.join(f'{x:.7f}' for x in values(n,'pooled'))+f' | {sum(i>0 for i in f)}/12 | {sum(i>1 for i in f)}/12 |')
s=controls[3]
assert sum(i>=2 for i in fails(s))>=4 and all(x>y for x,y in zip(values(s,'pooled'),pool))
out+=['','The main strong control exceeds every pooled ceiling. The table lists all per-regime failures for its development run.','',
 '| Regime | Miss | False | Direct | Response | Indirect | Failed ceilings |','|---|---:|---:|---:|---:|---:|---|']
for i,row in enumerate(metrics(s)):
 out.append(f'| {i+1} | '+' | '.join(f'{x:.6f}' for x in row)+' | '+', '.join(k for k,x,c in zip(names,row,cell) if x>c)+' |')
out+=['','All controls reached numerical grading. The grading process returns failure on over-limit values, leaving reward 0.0. Full traces are in final/. These are mechanical controls. No trial of a named frontier agent has been run.']
(a/'A-REPORT.md').write_text('\n'.join(out)+'\n')
seed=json.loads((a/'seed_spec.json').read_text())
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['two-tier multi-cohort molecular structural equations','adaptive nearest-ancestor screening and guarded conditional independence','signed directed network estimation and path response propagation'],wrong_controls_failed=len(controls),strong_baseline_failed_regimes=sum(x>0 for x in fails(s)))
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
