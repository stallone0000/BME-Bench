from show import read,rows,Path,json
import os, re
base=Path(__file__).resolve().parent
os.chdir(base)
a=base.parent
task=a.parents[1]/'tasks'/a.name
labels='wave slope rate codes map'.split()
axis=labels*2+'peak_rate amplitude step peak_map'.split()
limits=[float(x) for x in re.findall(r'\d*\.\d+', (task/'tests/metrics.py').read_text().split('pool =')[1].split('def bins')[0])]
assert len(limits)==14
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','blind_strong']
suites=['dev','fresh','unseen']
runs={n:read('release/'+n+'.log') for n in controls+['oracle_'+s+i for s in suites for i in '12']}
for n,d in runs.items():
 assert d['mem']<3072 and float(d['score'])==int(n.startswith('oracle'))
 if n.startswith('oracle'): assert d['sec']<120
for s in suites:
 assert runs['oracle_'+s+'1']['cases']==runs['oracle_'+s+'2']['cases']
dev=runs['oracle_dev1']
assert [c['metrics'] for c in dev['cases']]==[c['metrics'] for c in read('oracle_trial.log')['cases']]
def fail(v,l):
 return [k for k,x,y in zip(labels,v,l) if x>y]
def failed(d):
 return {k:fail(v['mean'],limits[5:10]) for k,v in d['families'].items() if v['mean']}
def multi(d):
 return sum(len(v)>=2 for v in failed(d).values())
assert multi(runs[controls[3]])>=4
report=Path('intro.md').read_text()
report+="""
## Error ceilings and measured headroom

Each entry shows the raw error followed by 100 × (1 − error / ceiling). Worst regime means and individual maxima are taken independently per axis. The last four rows are clip safeguards. The code distance compares 75 discrete selections per clip. Shape, digest, calibration and finite-value checks are exact and all 36 passed on each oracle replay.

| Scope | Error | Ceiling | Dev | Fresh | Post-freeze |
|---|---|---:|---:|---:|---:|
"""
for i,(name,l) in enumerate(zip(axis,limits)):
 scope='Pooled' if i<5 else 'Worst regime' if i<10 else 'Peak'
 report+=f'| {scope} | {name} | {l} |'
 for s in suites:
  x=rows(runs['oracle_'+s+'1'])[i]
  report+=f' {x:.7f} ({100*(1-x/l):.2f}%) |'
 report+='\n'
report+="""
## Docker verification

The authorized ARM64 CPU base ran offline with two CPUs, 2800 MiB memory and swap limit, read-only source mounts and automatic removal. Memory is the container cgroup peak. Seconds cover tests/test.sh including parent startup. Case records matched exactly across both runs of each suite.

| Implementation | Reward | Passed | Failed | Seconds | MiB | Regimes failing at least two means |
|---|---:|---:|---:|---:|---:|---:|
"""
for n,d in runs.items():
 c=d['counts']
 m=multi(d) if d['pooled'] else 'Interface'
 report+=f"| {n} | {d['score']} | {c['pass']} | {c['fail']} | {d['sec']:.3f} | {d['mem']:.1f} | {m} |\n"
slow=max(d['sec'] for n,d in runs.items() if n.startswith('oracle'))
report+=f"""
The slowest Docker verification leaves {600/slow:.2f}× timeout coverage. The nop and standalone controls leave the required methods unimplemented. The standalone helper estimates chrominance and spectral rate outside the interface. The static method interpolates gaps, subtracts passive medians, bandpasses and estimates gains by projection. The strong numerical control fits a robust quadratic reference surface and reflected color, then applies rank-one consensus and chirp-initialized nonlinear harmonic fitting through persistence. The blind strong control is byte-identical to B's alternating regression with cosine drift and inverse persistence.

| Control | Wave | Slope | Rate | Codes | Map | Pooled violations |
|---|---:|---:|---:|---:|---:|---|
"""
for n in controls[2:]:
 p=runs[n]['pooled']
 report+='| '+n+' | '+' | '.join(f'{x:.7f}' for x in p)+' | '+', '.join(fail(p,limits))+' |\n'
report+="""
| Regime | Strong numerical violations | Blind strong violations |
|---|---|---|
"""
for k in dev['families']:
 report+='| '+k+' | '+' | '.join(', '.join(failed(runs[n])[k]) or 'None' for n in controls[3:])+' |\n'
report+=Path('native.md').read_text()
(a/'A-REPORT.md').write_text(report)
status=json.loads(Path('previous-status.json').read_text())
status.update(wrong_controls_failed=len(controls),strong_baseline_failed_regimes=multi(runs[controls[3]]))
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
