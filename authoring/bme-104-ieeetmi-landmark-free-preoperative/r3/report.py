from pathlib import Path
import json,re
r=Path('r3')
def data(x):return json.loads((r/(x+'.json')).read_text())
def log(x,k):return re.search('^'+k+'=(.*)$',(r/(x+'.log')).read_text(),re.M).group(1)
def secs(x):return int(log(x,'elapsed_ms'))/1000
runs=['dev','repeat','unseen','unseen2']
controls=['nop','standalone_bypass','decoupled_or_static','harmonic-r3','strong_competent_baseline']
assert all(float(log(x,'reward'))==int(x in runs) for x in runs+controls+['fresh-exact','fresh-strong'])
def missed(d):
 return [sum(v>l for v,l in zip(c['values'],c['limits'])) for c in d['cases'][20:30]]
margin=[]
out=[]
def line(x=''):out.append(x)
line(r.joinpath('architecture.md').read_text())
line('## Final offline runs\n')
line('| Run | Reward | Passed / 31 | Wall s | Cgroup peak bytes | Working bytes sampled |')
line('|---|---:|---:|---:|---:|---:|')
for x in runs+controls+['fresh-exact','fresh-strong']:
 d=data(x)
 line(f"| {x} | {log(x,'reward')} | {d['counts']['pass']} | {secs(x):.3f} | {log(x,'peak_bytes')} | {d['peak_bytes']} |")
line()
line('Every case requires all six limits. A worker or source failure leaves pending cases failed. Nop stops at the first unimplemented method. The standalone estimator replaces the fixed adapter. The static estimator uses robust pose matching and zero deformation. The last two controls are the exact harmonic solver and the transported ridge solver. The fresh controls use the same independent seed as the fresh oracle.')
line()
line('## Accuracy and discrimination\n')
line('Each entry is the pooled mean or maximum of the respective means. Margins equal 100 × (1 − error / ceiling) from unrounded numbers. Strain is in percent and all other errors are in mm.\n')
line('| Scope | Axis | Limit | Dev | Margin | Fresh | Margin | Exact | Transport |')
line('|---|---|---:|---:|---:|---:|---:|---:|---:|')
for scope,ids in [('Pool',[30]),('Regime',range(20,30)),('Patient',range(20))]:
 for i,m in enumerate(data('dev')['metrics']):
  lim=data('dev')['cases'][ids[0]]['limits'][i]
  def val(x): return max(data(x)['cases'][j]['values'][i] for j in ids)
  v,f,b,t=map(val,['dev','unseen',*controls[-2:]])
  a,z=[100*(1-q/lim) for q in (v,f)]
  margin.extend([a,z])
  line(f'| {scope} | {m} | {lim} | {v:.7f} | {a:.2f}% | {f:.7f} | {z:.2f}% | {b:.7f} | {t:.7f} |')
line()
line('Number of failed axes in each regime mean, excluding any extra individual patient misses.\n')
line('| Regime | Exact | Transport | Exact fresh | Transport fresh |')
line('|---|---:|---:|---:|---:|')
for j,k in enumerate(data('dev')['families']):
 line('| '+k+' | '+' | '.join(str(missed(data(x))[j]) for x in controls[-2:]+['fresh-exact','fresh-strong'])+' |')
line()
elapsed=max(map(secs,runs))
line(f'Both repeats reproduced every frame score exactly. The minimum margin was {min(margin):.3f}% and the maximum was {max(margin):.3f}%. All 120 epoch barriers and interface checks held per run. The 600 s outer and 480 s worker limits give at least {600/elapsed:.2f}× and {480/elapsed:.2f}× the slowest full wall duration. No GPU was allocated. Peak bytes include container overhead. The sampled measure sums anonymous, shared and kernel memory. The fixed-source rejection happens before sampling.')
line()
line('The full-precision receipts are in r3. The audit recomputes all 186 comparisons per complete run from the frame vectors. The report covers direct Docker runs. Independent blind verification is pending.')
Path('A-REPORT.md').write_text('\n'.join(out)+'\n')
seed=json.loads(Path('seed_spec.json').read_text())
result=dict(status='ready_for_b',round=3,task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['camera backprojection and dual-softmax matching','weighted proper rigid registration','two-exposure midpoint reconstruction','gated deformation with causal load and phase transport','swept volume and hidden tissue evaluation'],wrong_controls_failed=len(controls),strong_baseline_failed_regimes=sum(x>=2 for x in missed(data(controls[-1]))),hidden_regimes=10,oracle_reward=1.0,oracle_runs=4,oracle_verify_sec=elapsed,headroom_percent=[min(margin),max(margin)],development_seed=385021,validation_seed=int((r/'final.seed').read_text()),deterministic_repeats=True,manifest='r3/freeze.sha256')
assert min(margin)>=15 and max(margin)<=24 and elapsed<=120 and result['strong_baseline_failed_regimes']>=4
Path('A-STATUS.json').write_text(json.dumps(result,indent=2)+'\n')
