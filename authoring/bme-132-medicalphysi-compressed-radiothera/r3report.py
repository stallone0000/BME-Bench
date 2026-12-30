from r3metrics import *
from hashlib import sha256
r=a/'r3'
runs='dev1 dev2 fresh1 fresh2 blind1 blind2 holdout1 holdout2 stress1 stress2 pilot1 original'.split()
controls='nop standalone_bypass decoupled_or_static strong_competent_baseline b_joint'.split()
results={n:json.loads((r/f'{n}.json').read_text()) for n in runs+controls}
def check(d,e):
    assert d['counts']['pass']==12*e and d['counts']['fail']==12*(1-e)
    assert all('incomplete' not in c['errors'] for c in d['cases'])
for n,d in results.items():
    check(d,int(n in runs))
    assert d['peak_bytes']<3*1024**3
for name in ['dev','fresh','blind','holdout','stress']:
    for key in ['cases','families','pooled']:
        assert results[name+'1'][key]==results[name+'2'][key]
assert results['original']['cases']==results['dev1']['cases']
for line in (a/'b-controls/r2blind/frozen.sha256').read_text().splitlines():
    h,p=line.split()
    source=r/'original_score.py' if p=='score.py' else t/'tests'/p
    assert sha256(source.read_bytes()).hexdigest()==h
jobs=Path((r/'native_path').read_text().strip())
native=[]
for agent in ['oracle','nop']:
    reward=int(agent=='oracle')
    path,=(jobs/agent).glob('*/verifier/results.json')
    d=json.loads(path.read_text())
    check(d,reward)
    job=json.loads((jobs/agent/'result.json').read_text())['stats']
    assert job['n_completed_trials']==1 and job['n_errored_trials']==0
    assert next(iter(job['evals'].values()))['metrics'][0]['mean']==reward
    native.append(f"| {agent} | {float(reward)} | {d['elapsed']:.3f} | {d['peak_bytes']} |")
    assert float(path.with_name('reward.txt').read_text())==reward
    assert json.loads((path.parents[1]/'result.json').read_text())['exception_info'] is None
    assert d['cases']==results['dev1' if reward else 'nop']['cases']
def both(name):
    return {c['family'] for c in results[name]['cases'] if {'Sensitivity','Delivery'}<=set(c['errors'])}
assert len(both('strong_competent_baseline'))>=4
lines=[(a/'r3notes.md').read_text(), '## Harbor 0.28.0','',
       '| Agent | Reward | Internal seconds | Sampled RSS bytes |','|---|---:|---:|---:|',*native,'','## Docker receipts','',
       '| Run | Reward | Pass / fail | Docker seconds | Cgroup peak bytes | Sampled RSS bytes |',
       '|---|---:|---:|---:|---:|---:|']
times=[]
for n,d in results.items():
    log=(r/f'{n}.log').read_text().splitlines()
    elapsed=int(log[-1].split()[1])/1000
    assert log[-3]==f'reward {float(n in runs)}' and int(log[-2]) < 3*1024**3
    if n in runs: times.append(elapsed)
    lines.append(f"| {n} | {float(n in runs)} | {d['counts']['pass']} / {d['counts']['fail']} | {elapsed:.3f} | {log[-2]} | {d['peak_bytes']} |")
assert max(times)<=120
lines+=['',f'The slowest full Docker run leaves {600/max(times):.2f}× outer and {548/max(times):.2f}× internal timeout coverage. Aggregate RSS sampled at 100 ms may miss short peaks. The cgroup high-water mark is a separate check.', '',
'## Measurements','',
'Each cell gives the value followed by 100 × (1 − value / limit). The maximum is over the six family maxima. Comparisons use unrounded values.','','| Axis | Statistic | Ceiling | Dev | Pilot | Fresh | Blind | Holdout | Stress |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
suites=['dev1','pilot1','fresh1','blind1','holdout1','stress1']
for k,pair in limits.items():
    for j,cap in enumerate(pair):
        row=[k,['Mean','Maximum'][j],str(cap)]
        for s in suites:
            val=metrics(results[s])[k][j]
            row.append(f'{val:.9g} ({100*(1-val/cap):.2f}%)')
        lines.append('| '+' | '.join(row)+' |')
lines+=['','## Controls and physical checks','',
'All 12 courses in every oracle run passed command bounds and positivity, sweep, model nonnegativity, both paths’ fraction peaks, voxel maxima, weighted organ means and hottest-volume exposures, full-dose positivity and target count and floor checks. These hard feasibility conditions carry no percentage margin. The verifier records violations by name.','',
'The untouched starter and separate dense bypass leave the invoked methods unchanged. The static solver ignores live telemetry. The projected baseline performs masked completion and projected refitting followed by feedback planning. The fifth control replays B’s independent joint L-BFGS and receding constrained planner. Its engine files match the private reference.','',
'| Control | Pooled Sensitivity | Pooled Delivery | Courses over both individual ceilings | Families over both | Other local failures |','|---|---:|---:|---:|---:|---|']
for n in controls:
    d=results[n]
    vals=[str(d['pooled'].get(k,'undefined')) for k in ['Sensitivity','Delivery']]
    other=sorted({x for c in d['cases'] for x in c['errors'] if not x.startswith('pooled ') and x not in ['Sensitivity','Delivery']})
    num=sum({'Sensitivity','Delivery'}<=set(c['errors']) for c in d['cases'])
    lines.append('| '+' | '.join([n,*vals,str(num),str(len(both(n))),', '.join(other) or 'None'])+' |')
lines+=['','## Reproduction','',
'Run `bash reproduce-r3.sh` here. See r3 for the Docker receipts, original scoring module, seed variants, image ID and native Harbor jobs. Native trial results match the Docker case rows. Both trial exceptions are null. The native runs use separate job directories to preserve B’s evidence.']
(a/'A-REPORT.md').write_text('\n'.join(lines)+'\n')
all_margins=[v for s in suites for v in margins(results[s])]
assert min(all_margins)>=15 and max(all_margins)<28
seed=json.loads((a/'seed_spec.json').read_text())
status=json.loads((a/'r2/A-STATUS.json').read_text())
status={k:status[k] for k in ['task_id','stack','subdomain','gpu_required','repo_url','commit_sha','real_system_mechanisms']}
assert status['commit_sha']==seed['head_sha'] and status['repo_url']==seed['repo_url']
status.update(status='ready_for_b',round=3,wrong_controls_failed=len(controls),
              strong_baseline_failed_regimes=len(both('strong_competent_baseline')),
              oracle_rewards=dict.fromkeys(runs,1.0),control_rewards=dict.fromkeys(controls,0.0),
              dev_seed=370081,holdout_seed=97512413,stress_seed=49273061,oracle_deterministic=True,
              image=(r/'image').read_text().strip(),headroom_percent=[min(all_margins),max(all_margins)],
              runtime_factor=600/max(times),harbor={'version':'0.28.0','oracle':1.0,'nop':0.0})
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
