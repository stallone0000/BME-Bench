from score import *
from hashlib import sha256
a=Path(__file__).resolve().parent.parent
t=a.parents[1]/'tasks'/a.name
controls='nop standalone_bypass decoupled_or_static strong_competent_baseline'.split()
names='dev1 dev2 fresh1 fresh2 blind1 blind2 blind3'.split()
runs={n:results(n) for n in names+controls}
for n in names+controls:
 d=runs[n]
 assert d['counts']['total']==355 and all(d['cases'][i]['pass'] for i in [0,-6])
 assert (d['counts']['pass']==355)==(n in names)
for name in ['dev','fresh','blind']:
 assert runs[name+'1']['cases']==runs[name+'2']['cases']
assert runs['blind2']['cases']==runs['blind3']['cases']
lines=[Path('intro.md').read_text()]
def write(*s):lines.extend(s)
ranges={}
for name in ['dev','fresh','blind']:
 d=runs[name+'1']
 write('','## '+('Role B panel' if name=='dev' else 'Validation panel' if name=='fresh' else 'Unseen stress panel'),'',
 '| Error | Mean | Limit | Margin | Maximum | Limit | Margin | Exam index |',
 '|---|---:|---:|---:|---:|---:|---:|---:|')
 margins=[]
 for ax,v,l,h,c,i in summary(d):
    margins.extend([margin(v,l),margin(h,c)])
    write(f'| {ax} | {v:.10g} | {l} | {margin(v,l):.3f}% | {h:.10g} | {c} | {margin(h,c):.3f}% | {i} |')
 ranges[name]=[min(margins),max(margins)]
 write('','| Exam | Attenuation | Temporal | Section | Calibration | Projection |','|---|---:|---:|---:|---:|---:|')
 for i in range(12):
    vals=[c for c in d['cases'] if c['name'].startswith(str(i)+'/') and 'value' in c]
    write('| '+vals[0]['family']+' '+str(i)+' | '+' | '.join(f"{c['value']:.9g}" for c in vals)+' |')
write('','## Verification and discrimination','','| Run | Reward | Pass | Fail | Seconds | Sampled RSS bytes | Failed pooled axes | Failed exam groups |','|---|---:|---:|---:|---:|---:|---:|---:|')
def misses(d):
 return [c for c in d['cases'] if c['family']=='pooled' and not c['pass']]
regimes=['spectrum','persistence','dropout','sparse']
for n,d in runs.items():
 counts=d['counts']
 ng=sum(not d['families'][r] for r in regimes)
 write(f"| {n} | {int(not counts['fail'])}.0 | {counts['pass']} | {counts['fail']} | {d['seconds']:.3f} | {d['peak_bytes']} | {len(misses(d))} | {ng} |")
strong=runs[controls[-1]]
write('','| Strong control | Mean | Maximum | Failed exams |','|---|---:|---:|---:|')
for ax,v,l,h,c,i in summary(strong):
 bad=sum(not q['pass'] for q in strong['cases'] if q['name'].endswith('/'+ax))
 write(f'| {ax} | {v:.10g} | {h:.10g} | {bad}/12 |')
print(ranges)
assert len(misses(strong))>=2 and ng==4
for r in regimes:
 assert len({c['name'].split('/')[-1] for c in strong['cases'] if c['family']==r and not c['pass']})>=2
write('','## Execution checks','')
for n in names:
 d=runs[n]
 checks={k:[c for c in d['cases'] if c['family']==k] for k in ['bounds','forward','adjoint']}
 assert all(len(v)==96 for v in checks.values())
 probes=[max(c['error'] for c in checks[k]) for k in ['forward','adjoint']]
 write(f"- {n} passed 96 stage bound checks and both sets of 96 operator probes. Largest forward and transpose errors were {probes[0]:.4g} and {probes[1]:.4g} against 1e−7.")
write('','Every run also requires the fixed dependency check, 60 examination ceilings, five means and a clean exit. Bounds include finite real arrays, shape, mask, locked encoder equality, drift, channel, token and guidance limits. There is no partial credit. Every repeat matched all 355 case records exactly in its suite.','',Path('notes.md').read_text())
old=json.loads(Path('previous.json').read_text())
status={k:old[k] for k in ('status','task_id','subdomain','stack','gpu_required','repo_url','commit_sha','real_system_mechanisms')}
status.update(dev_seed=843722,fresh_seed=39174652,blind_seed=60593219,wrong_controls_failed=len(controls),strong_baseline_failed_regimes=ng,strong_baseline_failed_pooled_axes=len(misses(strong)),verifier_cases=355,deterministic_repeats=True,headroom_percent=ranges,receipts='panel/',rewards={n:float(not d['counts']['fail']) for n,d in runs.items()})
if Path('jobs').exists():
 job=next(Path('jobs').glob('native-*'))
 trial=next(job.glob('bme-*'))
 read=lambda f:json.loads(f.read_text())
 assert read(job/'lock.json')['harbor']['version']=='0.28.0'
 summary_job=read(job/'result.json')['stats']
 assert summary_job['n_completed_trials']==1 and summary_job['n_errored_trials']==0
 result=read(trial/'result.json')
 assert result['exception_info'] is None and result['verifier_result']['rewards']['reward']==1
 native=results(trial)
 assert native['cases']==runs['dev1']['cases']
 runs['native']=native
 names.append('native')
 status.update(native_harbor_version='0.28.0',native_oracle_reward=1.0)
 write('',f"Harbor 0.28.0 job {job.name}, trial {trial.name}, completed without exception. The oracle matched all 355 development records with reward 1.0 in {native['seconds']:.3f} inner seconds and {native['peak_bytes']} peak sampled RSS bytes.")
all_sec=max(runs[n]['seconds'] for n in names)
sec=max(runs[n]['seconds'] for n in names if n!='blind1')
write('', 'The first blind run under concurrent load took 125.556 s. It passed the native resource gates and exceeded the 120 s authoring target. A third blind run followed the second for a consecutive pair under that target. All three receipts are included.')
rss=max(runs[n]['peak_bytes'] for n in names)
status.update(oracle_max_sec=all_sec,consecutive_pair_max_sec=sec,peak_sampled_rss_bytes=rss,task_timeout_multiple=600/all_sec)
write('',f'The slowest time across the consecutive pairs and native check was {sec:.3f} s. Including the slow first blind run, the 600 s timeout provided {600/all_sec:.2f}× headroom. Maximum sampled oracle RSS was {rss} bytes. Sampling can miss shorter peaks.')
assert min(v[0] for v in ranges.values())>=15 and max(v[1] for v in ranges.values())<=28
assert all_sec<150 and sec<=120 and rss<=3*2**30
(a/'A-REPORT.md').write_text('\n'.join(lines)+'\n')
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
