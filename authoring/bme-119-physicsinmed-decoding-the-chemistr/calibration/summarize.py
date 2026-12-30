from pathlib import Path
import json, re, math, ast
here=Path(__file__).resolve().parent
a=here.parent
t=here.parents[2]/'tasks'/a.name
s=(t/'tests/grade.py').read_text()
P,W=[ast.literal_eval(re.search('^'+key+r'=np.array\((.+)\)',s,re.M)[1]) for key in ['scales','individual']]
axes='Pulse Peroxide Oxygen Acidity Turnover Rate'.split()
for ax,p,w in zip(axes,P,W):
 assert f'| {ax} |' in (t/'environment/CONTRACT.md').read_text()
 row=next(r for r in (t/'environment/CONTRACT.md').read_text().splitlines() if r.startswith('| '+ax+' |'))
 assert list(map(float,row.split('|')[-3:-1]))==[p,w]
def load(name):
 d=here/name/'verifier'
 z=json.loads((d/'results.json').read_text())
 assert z['counts']['total']==13
 return z['cases'],(d/'reward.txt').read_text().strip()
def margin(v,l):
 return f'{100*(1-v/l):.3f}%'
def joint(c):
 return math.sqrt(sum((c['scores'][k]/p)**2 for k,p in zip(axes,P))/6)
def runtime(name):
 s=(here/(name+'.log')).read_text()
 m=re.search(r'real\s+(\d+)m([\d.]+)s',s)
 return int(m[1])*60+float(m[2]),int(s.splitlines()[1])
print('''# Paired-cell dosimetry repair

The original grader reproduced the archived solver's 13/13, including pooled pulse 0.003873345074559 and turnover 0.004933962830273. The new maxima are 0.00370 and 0.00455. All six individual limits tightened. The pool has four single-quantity limits and one peroxide and pH response limit. This balances two chemical outcomes with different worst draws. At a separate pH ceiling of 0.000079, the pilot had only 10.57% headroom. Equal weighting of the two normalized squared errors gives both outcomes a role in the pooled check while the individual bounds prevent trading away either outcome. To limit simultaneous moderate errors within a single exposure, the verifier also caps the RMS of six ratios to the published scales at 1.45. The public contract now specifies the gain range 3–5, cross-talk, memory range, sampling, gate boundaries and offline access.

All 12 frozen NPZ hashes match b-freeze.sha256. Only grade.py differs in that manifest. The physics, score components, record weights, oracle, detector, faults and seeds of this suite are unchanged. The contract and grading code share the limits below. The oracle was unchanged throughout calibration. Results apply to these records and cannot guarantee the same margins for arbitrary randomized draws.

## Physical execution

The driver invokes the edited UnitCell and the upstream chunk builder. Each delivered dose and finite width sets instantaneous production from the interpolated LET yields and rate scaling. Both cells propagate 15 dynamic species through irradiation and recovery to 500 s. The reference obtains the quadratic dynamics from the supplied 73-channel mass-action kernel and derivatives. It propagates log-dose sensitivities, fits a swept modulation with jitter, drift and detector memory, and averages over overlapping disturbance intervals using fixed-seed sampling. Target replay integrates three gross pathways with the state. The upstream endpoint rate kernel supplies speeds. The grader observes all calls, checks immutable files and compares the submitted trajectory against a separate integration of the submitted doses before enforcing the truth-based gates.

The read-only repository check in calibration/golden.log compared 30 Gy runs at 1, 1000 and 1000000 Gy/s in 1% and 5% oxygen with the upstream grid. Absolute differences were below 1.68e-6 µM oxygen, 2.65e-6 µM peroxide and 3.28e-7 minimum pH. See PROVENANCE.md for the paper and source mapping. These are homogeneous water phantoms with no patient outcome claim.

## Oracle verification

Headroom equals 100 × (1 − error / maximum). Frozen seeds are 813207–813218. Two disjoint additional draws use the same design with independent pulse trains, noise, detector parameters and dropouts. The pilot (962451–962462) exposed larger pH errors and lower pooled errors on most other axes. Fresh (962463–962474) is the second independent stress draw. Both were run before finalizing bounds and replayed twice after calibration. All draws are reported. The five pooled errors and the worst joint error are the binding criteria on frozen and fresh. Individual ceilings protect against isolated errors. Some have more than 28% room on one draw because their peaks vary between draws. The pilot also has over 28% room on four pooled axes and is included as a variability check. Peroxide and acidity use scales 0.000200 µM and 0.000080 pH units.
''')
for suite in ['frozen','fresh','pilot']:
 names=[f'{suite}-oracle-{i}' for i in (5,6)]
 z,r=load(names[0]); y,q=load(names[1])
 assert r==q=='1.0' and all(c['pass'] for c in z+y)
 for c,d in zip(z,y):
  assert {k:v for k,v in c.items() if k!='peak_kib'}=={k:v for k,v in d.items() if k!='peak_kib'}
 times,peaks=zip(*(runtime(n) for n in names))
 assert max(times)<120 and max(peaks)<=3*1024**3
 print(f'### {suite.title()}\n\nBoth runs passed 13/13 with identical score and consistency values. Docker elapsed {times[0]:.3f} and {times[1]:.3f} s. The 600 s timeout allows {600/max(times):.2f}× the slower time. Maximum cgroup peak was {max(peaks)/2**20:.2f} MiB of 3072 MiB.\n')
 print('| Axis | Pooled | Limit | Margin | Worst | Limit | Margin |\n|---|---:|---:|---:|---:|---:|---:|')
 for k,p,w in zip(axes,P,W):
  u=z[-1]['scores'][k];v=max(c['scores'][k] for c in z[:-1])
  assert v/w<=.85
  if k in ('Peroxide','Acidity'):
   print(f'| {k} | {u:.12g} | paired | — | {v:.12g} | {w} | {margin(v,w)} |')
   continue
  assert u/p<=.85
  if suite!='pilot':assert u/p>=.76
  print(f'| {k} | {u:.12g} | {p} | {margin(u,p)} | {v:.12g} | {w} | {margin(v,w)} |')
 pair=z[-1]['ratios']['PeroxideAcidity']
 assert .76<=pair<=.85
 print(f'| Peroxide and acidity | {pair:.12g} | 1 | {margin(pair,1)} | — | — | — |')
 j=max(c['joint'] for c in z[:-1])
 assert .76<=j/1.45<=.85
 print(f'| Joint | — | — | — | {j:.12g} | 1.45 | {margin(j,1.45)} |')
 for i,(k,l) in enumerate(zip(['State','Increment','Transformed speed','Total dose error'],[2e-6,2e-6,2e-4,1e-6])):
  v=max(c['consistency'][i] if i<3 else c['total_error'] for c in z[:-1])
  print(f'| {k} | — | — | — | {v:.12g} | {l} | {margin(v,l)} |')
 print()
print('''## Frozen controls

Nop leaves the entry points unimplemented. Standalone supplies a separate solver and leaves the mandatory path untouched. Static replays programmed doses with full chemistry. Independent strong fits a robust trend and free doses through the sensitivity map. Strong competent fits a frequency grid with varying quadratures, nonlinear refinement and robust nuisance and pulse fitting. The archived oracle adds a swept carrier and interval despiking. The exact Role B strong control in a-controls/b_strong fits a modulated sweep and uses Huber corrections with graded implicit sensitivities. All controls used fresh offline containers.

| Control | Passed | Failed | Failed records (zero-based) | Pool | Reward |
|---|---:|---:|---|---|---:|''')
controls=['nop','standalone_bypass','decoupled_or_static','independent_strong','strong_competent_baseline','previous_oracle','b_strong']
rows={}
for ctrl in controls:
 z,r=load(f'frozen-{ctrl}-5')
 assert r=='0.0'
 rows[ctrl]=z
 bad=[str(i) for i,c in enumerate(z[:-1]) if not c['pass']]
 n=sum(c['pass'] for c in z)
 print(f"| {ctrl} | {n} | {13-n} | {', '.join(bad)} | {'pass' if z[-1]['pass'] else 'fail'} | {r} |")
print('\n| Control | '+' | '.join(axes)+' |\n|---|'+'---:|'*6)
for ctrl,z in rows.items():
 if z[-1]['scores']:
  print('| '+ctrl+' | '+' | '.join(f'{v:.12g}' for v in z[-1]['scores'].values())+' |')
for ctrl in controls[-3:]:
 z=rows[ctrl]
 print(f'\nIndividual violations for {ctrl}\n')
 assert all('scores' in c for c in z)
 multi=0
 for i,c in enumerate(z[:-1]):
  assert max(x/y for x,y in zip(c['consistency'],[2e-6,2e-6,2e-4]))<=1
  fails=[ax for ax,l in zip(axes,W) if c['scores'][ax]>l]
  multi+=len(fails)>=2
  if c['joint']>1.45:fails.append('Joint')
  if fails: print(f"* Record {i} ({c['family']}) exceeded "+', '.join(fails)+'.')
 if ctrl=='strong_competent_baseline':assert multi>=4
assert sum(not c['pass'] for c in rows['previous_oracle'][:-1])>=4
print('''
## Audit trail

Run bash calibration/verify.sh from this authoring directory and then python3 calibration/summarize.py. The final runs have suffixes 5 and 6. Each launch uses --rm, no network, two CPUs and 3 GiB. Logs include cgroup peaks in bytes. The solution smoke passed. The old grader is saved as calibration/original-grade.py. The two additional model.py files differ from the frozen generator only by seed. The public hash manifest covers the 14 agent-facing files. The freeze manifest remains the original Role B historical record.''')
status=json.loads((a/'A-STATUS.json').read_text())
status.update(status='ready_for_b',wrong_controls_failed=len(controls),strong_baseline_failed_regimes=sum(not c['pass'] for c in rows['strong_competent_baseline'][:-1]))
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
