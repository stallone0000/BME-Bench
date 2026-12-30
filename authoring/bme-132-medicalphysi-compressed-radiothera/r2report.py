import json,re,hashlib
from pathlib import Path
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
r=a/'r2'
seed=json.loads((a/'seed_spec.json').read_text())
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
runs=['dev1','dev2','fresh1','fresh2','frozen1','pilot1','blind1','blind2']
def data(n):
 return json.loads((r/(n+'.json')).read_text())
def log(n):
 lines=(r/(n+'.log')).read_text().splitlines()
 assert lines[:2]==['Interface OK']*2
 return float(lines[-3].split()[1]),int(lines[-2]),float(lines[-1].split()[1])/1000
def metrics(n,k):
 d=data(n)
 return d['pooled'][k],max(x['metrics'][k] for x in d['cases'])
limits={}
for line in (t/'environment/CONTRACT.md').read_text().splitlines():
 if line.startswith('| ') and ' | 0.' in line:
  fields=line.split('|')
  limits[fields[1].strip()]=tuple(map(float,fields[-3:-1]))
assert len(limits)==6
margins=[]
table=[]
for k,L in limits.items():
 for j,lim in enumerate(L):
  row=[k,['mean','maximum'][j],str(lim)]
  for n in ['dev1','fresh1','frozen1','pilot1','blind1']:
   val=metrics(n,k)[j]
   margin=100*(1-val/lim)
   margins.append(margin)
   row.append(f'{val:.8g} ({margin:.2f}%)')
  table.append('| '+' | '.join(row)+' |')
print(*table,sep='\n')
print(min(margins),max(margins))
def table_rows(names):
 out=[]
 for n in names:
  d=data(n)
  reward,peak,elapsed=log(n)
  assert reward==int(n in runs) and d['error'] is None and d['counts']['pass']==12*reward
  assert peak<=3*1024**3 and d['peak_bytes']<=3*1024**3
  if reward: assert elapsed<=120
  out.append(f"| {n} | {reward} | {d['counts']['pass']} / {d['counts']['fail']} | {elapsed:.3f} | {peak} | {d['peak_bytes']} |")
 return '\n'.join(out)
for suite in ['dev','fresh','blind']:
 x,y=[data(suite+i) for i in '12']
 assert x['cases']==y['cases'] and x['pooled']==y['pooled']
for n in ('strong_competent_baseline','frozenStrong'):
 assert all({'Sensitivity','Delivery'}<=set(row['errors']) for row in data(n)['cases'])
assert len({x['family'] for x in data('strong_competent_baseline')['cases']})==6
for src,dst in [('weighted','factors'),('optimization','optimization')]:
 assert (a/f'b-controls/r1/{src}.inc').read_bytes()==(a/f'a-controls/strong_competent_baseline/{dst}.inc').read_bytes()
physical=[]
for n in ['dev1','fresh1','frozen1','pilot1','blind1']:
 rows=[x['physical'] for x in data(n)['cases']]
 def worst(prefix,op=max):return op(v for d in rows for k,v in d.items() if prefix in k)
 vals=[worst(k,min) for k in ['cap_slack','sweep_slack','target_min','coverage']]+[worst(k) for k in ['_peak','_max_ratio','_mean_ratio','_hot_ratio']]
 physical.append('| '+n+' | '+' | '.join(f'{x:.7g}' for x in vals)+' |')
timing=max(log(n)[2] for n in runs)
header='''| Run | Reward | Pass / fail | Seconds | Cgroup peak bytes | Sampled RSS bytes |
|---|---:|---:|---:|---:|---:|'''
report=f"""# Role A repair · Round 2

## Scope and evidence

The Round 1 report identified a cap violation and a passing projected refit. The earlier Round 0 audit covered a different task version. All observations below use the adaptive verifier in Docker on ARM64. The logs in r2 include startup, starter and installed smoke, solution installation and grading. The original B generator in frozen.py has SHA-256 {hashlib.sha256((r/'frozen.py').read_bytes()).hexdigest()}. The dev suite uses seed 78211 with the new localized fluence boost and two terminal field restrictions. The fresh seed is 4269217. It was first run after fixing the oracle. Two worst-case ceilings (Fields and Delivery) were tightened after reviewing margins. The final Docker reruns reproduce every measurement and pass flag from the prior runs in r2/prepin. Seed 911819 is a development pilot. Seed 867163 was generated after all thresholds and solver code were fixed for a second independent blind check. Each seed advances by 197 per family and one per variant. These are synthetic photon calculations with no patient validation.

## Execution path

The verifier freezes both framework prefixes and the package initializer. It runs the original strict threshold and seeded residual decomposition for every course, keeps the CSR support and evaluates the adapted lifted dose expression with registered x and its latent product. A separate dense calculation provides the feedback and reference field doses. The two unprivileged workers exchange only the submitted numerical model through the parent. Commands precede future telemetry. The full paper mapping is in PROVENANCE.md.

The oracle balances residual, field, sensitivity and anticipated field delivery errors by jointly optimizing both factors and nonnegative CSR values. The adjoint weight rose from 70 to 140 and the delivery weight from 115 to 135. The controller plans in normalized units with the current transfer and a discounted forecast. It keeps the next slot explicit and groups later slots with multiplicity in the terminal dose, regularization and biological constraints. The grouped windows approximate future availability. Only the current command is used. The full course is re-evaluated after each observation. This bounds the dense QP size even for eight fractions. The final machine-unit clip follows all scaling. The strict verifier comparison is unchanged. The boundary regression recorded in r2/cap.log gives { (r/'cap.log').read_text().strip() }.

## Oracle receipts

{header}
{table_rows(runs)}

Repeated dev, fresh and blind results match exactly including every case metric, physical diagnostic and pooled value. Peak memory and elapsed time can vary. The slowest run leaves {600/timing:.2f}× outer and {548/timing:.2f}× inner timeout coverage. Each run uses two CPU cores, single-thread numerical libraries, disabled networking and a 3 GiB memory and swap limit. Cgroup peak and 100 ms aggregate RSS are separate measurements. Sampling can miss short peaks.

## Quantitative checks

Each entry gives measured value and unused percentage of the public ceiling, computed before rounding. Every family contributes two equally weighted courses. Maximum means the worst of all family maxima.

| Axis | Statistic | Limit | Dev | Fresh | B original | Pilot | Blind |
|---|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(table)}

Hard physical boundaries are feasibility checks. The cap and sweep columns are minimum absolute slack before tolerance. Target floor and covered fraction are minima against 0.90 and 0.95. Peak is the highest normalized fraction dose against 1.28. The last three columns show maximum use of each supplied limit across both dose paths. Zero cap slack is allowed.

| Suite | Cap | Sweep | Floor | Coverage | Peak | Voxel ratio | Mean ratio | Hot ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(physical)}

## Controls

{header}
{table_rows(controls+['frozenStrong'])}

The untouched workspace issues zero commands. The separate dense optimizer leaves the required entry points unchanged. Both runs record twelve zero-dose failures and omit undefined Delivery. The static control optimizes each nominal slot without telemetry or feedback. Its individual failures include {', '.join(sorted(set(e for row in data('decoupled_or_static')['cases'] for e in row['errors'] if not e.startswith('pooled'))))}.

The strong control uses byte-identical copies of B's weighted.inc and optimization.inc. It performs 40 completion updates and 55 projected support steps followed by a current-transfer feedback QP with sweep and organ constraints. On the original generator it reproduces pooled Delivery {metrics('frozenStrong','Delivery')[0]:.12g} and Target {metrics('frozenStrong','Target')[0]:.12g}. On the revised suite its pooled Sensitivity is {metrics(controls[-1],'Sensitivity')[0]:.12g} and Delivery is {metrics(controls[-1],'Delivery')[0]:.12g}. Every course independently exceeds both individual ceilings on both generators. Target and Burden pass for this control. The two discriminating axes measure adjoint response and actual field contributions.

## Reproduction

Run bash reproduce-r2.sh from the authoring directory. For individual runs, build the environment with the designated tag and run repair.sh with the receipt names above. Run python3 handoff.py and python3 r2report.py to check the manifest and receipts. Remove the temporary image afterward. This is a Docker verification handoff for independent Harbor evaluation.
"""
assert min(margins)>=15 and max(margins)<=24
for n in ['dev1','fresh1']:
 for k,L in limits.items():
  for val,lim in zip(metrics(n,k),L): assert .18<=1-val/lim<=.24
for n in controls+runs[:-2]+['frozenStrong']:
 prior=json.loads((r/'prepin'/(n+'.json')).read_text())
 assert prior['cases']==data(n)['cases'] and prior['pooled']==data(n)['pooled']
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],
 gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],
 real_system_mechanisms=['fixed-support sparse plus low-rank photon influence calibration',
 'field-resolved forward and volume-moment adjoint validation',
 'registered multi-fraction control with live feedback and sweep limits',
 'independent dose and volume-weighted biological exposure checks'],
 wrong_controls_failed=len(controls),strong_baseline_failed_regimes=6,
 round=2,oracle_rewards={n:log(n)[0] for n in runs},control_rewards={n:log(n)[0] for n in controls},
 dev_seed=78211,validation_seed=4269217,blind_seed=867163,oracle_deterministic=True,image=(r/'image').read_text().strip(),
 headroom_percent=[min(margins),max(margins)],runtime_factor=600/timing)
(a/'A-REPORT.md').write_text(report)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
