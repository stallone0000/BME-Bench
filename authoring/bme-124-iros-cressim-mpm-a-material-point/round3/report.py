from pathlib import Path
from collections import Counter
import json,re
def read(name):
 return json.loads(Path(name+'.json').read_text())
lines=[Path('brief.md').read_text()]
add=lines.append
axes='tissue interface impulse moment markers deformation'.split()
add('''## Binding error gates

Margin is 100 × (1 − score / ceiling). Worst is the maximum of 12 errors for that axis. The same individual cap applies to every specimen. Both pooled and worst margins are checked independently.

| Gate | Axis | Ceiling | Development | Margin | Holdout | Margin |
|---|---|---:|---:|---:|---:|---:|''')
margins=[]
for kind in ['mean','worst']:
 for key in axes:
  fields=[]
  for suite in ['final','fresh']:
   sel=[c for c in read(suite+'-oracle1')['cases'] if c['family']==key and (c['name']=='mean')==(kind=='mean')]
   val=max(c['value'] for c in sel)
   cap=sel[0]['limit']
   margin=100*(1-val/cap)
   margins.append(margin)
   assert 18<=margin<=24, (kind,key,suite,margin)
   fields.append(f'{val:.9f} | {margin:.3f}%')
  add(f'| {kind} | {key} | {cap} | '+ ' | '.join(fields)+' |')
add('''
## Docker checks

Each run includes build and isolation, 12 midpoint comparisons, 72 specimen scores and six mean scores. A failed simulation vetoes the affected checks. The final two columns count independent numerical failures by family and specimens with two or more failed score axes. Cgroup peaks are bytes. Time covers test.sh including the static build.

| Run | Pass | Fail | Reward | Seconds | Peak | Numerical failures | ≥2 axes |
|---|---:|---:|---:|---:|---:|---|---:|''')
assert Path('final-smoke.log').read_text().count('Interface OK')==2
controls=['nop','standalone_bypass','decoupled_or_static','cauchy','strong','adapted','joint']
for s in ('final','fresh'):
 assert Path(s+'-oracle1.json').read_bytes()==Path(s+'-oracle2.json').read_bytes()
times=[]
for name in ['final-oracle1','final-oracle2','fresh-oracle1','fresh-oracle2']+['final-'+x for x in controls]:
 d=read(name)
 log=Path(name+'.log').read_text().strip().splitlines()
 m,sec=re.search(r'real\s+(\d+)m([\d.]+)s','\n'.join(log)).groups()
 elapsed=int(m)*60+float(sec)
 score=float(log[-2])
 peak=int(log[-1])
 assert peak<3*2**30
 c=d['counts']
 bad=[x for x in d['cases'] if not x['pass'] and x['family'] in axes]
 counts=Counter(x['name'] for x in bad if isinstance(x['name'],int))
 failed=sum(n>=2 for n in counts.values())
 if 'oracle' in name:
  assert score==1 and c['pass']==91 and elapsed<120
  times.append(elapsed)
  assert max(x['ratio'] for x in d['cases'] if x['family']=='midpoint')<=1
 else:
  assert score==0
  if name.split('-')[1] in controls[3:]:
   assert failed>=4 and not any('error' in x for x in d['cases'])
   assert all(x['pass'] for x in d['cases'] if x['family'] in ['host','midpoint'])
 failures=', '.join(f'{k} {v}' for k,v in Counter(x['family'] for x in bad).items()) or 'none'
 add(f"| {name} | {c['pass']} | {c['fail']} | {score} | {elapsed:.3f} | {peak} | {failures} | {failed} |")
 if name=='final-joint': joint=failed
add(f'''
The repeated results files are byte-identical within each panel. Slowest verification took {max(times):.3f} s, leaving {600/max(times):.2f}× timeout coverage. All four oracle runs pass the host gate, parameter and phase ranges, all 12 raw midpoint checks, grid containment, positivity and replay determinant limits, inactive pair zeros and simultaneous contact checks. These are vetoes with no percentage margin. The numerical margins span {min(margins):.3f}% to {max(margins):.3f}%. Per-specimen values and limits are retained in each results JSON.

## Wrong controls

The starter and standalone predictor leave the graded host untouched. The latter builds and runs a separate predictor before verification. The static alternative uses prescribed twists without feedback and violates the observer. The final four controls use the independent full coupling implementation in a-controls/blind-core. All pass raw midpoint and build checks.

* cauchy and strong are byte-identical copies of the B Cauchy and Huber estimators in b-controls/blind3. They retain the default phase and are also evaluated for physical parameter recovery.
* adapted uses pairwise visible marker differences, a median initialization, iterative robust phase regression and applies exposure to the physical predictions and sensitivities. It alternates with the coupled Cauchy fit for up to 15 iterations.
* joint is the strong competent baseline for this repair. It fits all ten parameters and all 48–56 clock variables simultaneously by bounded damped Gauss–Newton with full vector Cauchy weights, exact edge-based integer alignment, weighted drift and registration elimination and up to 15 iterations. Both faulty and clean phases are legal values. On the pre-repair timing pilot it passed 91/91 (clock-results/final-joint.json). With competing phases it fails both sampled load families on {joint} specimens. See a-controls/joint.cpp and final-joint.json. This comparison isolates a numerical failure after successful physical integration, independent of any changes to the output schema.
''')
Path('../A-REPORT.md').write_text('\n'.join(lines))
seed=json.loads(Path('../seed_spec.json').read_text())
status={k:seed[k] for k in ('task_id','subdomain','stack','repo_url')}
status.update(status='ready_for_b',gpu_required=False,commit_sha=seed['head_sha'],wrong_controls_failed=len(controls),strong_baseline_failed_regimes=joint,oracle_runs_passed=4,real_system_mechanisms=['3D affine grid transfers and finite strain with relaxing stress','simultaneous two-way needle and strand impulse and torque feedback','coupled acquisition clock and material inference with preload transfer'])
Path('../A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
