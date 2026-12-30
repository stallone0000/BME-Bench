from pathlib import Path
import ast,json,re
root=Path(__file__).resolve().parent
a=root.parent
t=a.parents[1]/'tasks'/a.name
def read(path):return json.loads(path.read_text())
runs='oracle_1 oracle_2 nop standalone_bypass decoupled_or_static replay64 strong_competent_baseline strong256'.split()
res={k:read(root/k/'results.json') for k in runs}
axes='lineage marker dispersion change covariance'.split()
hard='format density joint mass range'.split()
rows=res['oracle_1']['cases']
for x,y in zip(rows,res['oracle_2']['cases']):
 assert x['passed'] and y['passed'] and {k:v for k,v in x.items() if k!='seconds'}=={k:v for k,v in y.items() if k!='seconds'}
limits=ast.literal_eval((t/'tests/reference.py').read_text().split('LIMITS = np.array(')[1].split(')')[0])
public=[[float(x) for x in line.split('|')[2:-1]] for line in (t/'environment/CONTRACT.md').read_text().splitlines() if line.startswith(('| D ','| Pooled'))]
assert limits==public
classes=[4 if int(d)>=224 else (int(f)-6)//2 for _,d,n,m,f in map(str.split,(root/'validated.log').read_text().splitlines())]+[5]
assert len(classes)==len(rows)==13
def pct(x,l):return f'{100*(1-x/l):.3f}%'
def fmt(v):return ' / '.join(f'{x:.8g}' for x in v)
times=[max(map(float,re.findall(r'0m([0-9.]+)s',(root/(k+'.time')).read_text()))) for k in runs[:2]]
peak=max(int((root/k/'peak').read_text()) for k in runs)
out=f"""# Role A repair 2 · progressive posterior display

## Finding and repair

The previous independent 64-start control passed twice. Its workload had exactly F equally frequent topology modes for the first F slots. The repaired generator draws from F+5 modes with unequal frequencies, broadens branch-date and log-size variation, and allows draw-specific internal state changes. Each informative split retains at least one informative child. The 12 deterministic ensembles have 11–17 observed topologies each, always more than F. See repair2/validated.log for draw count, tip count, distinct topologies and F. The private validator also checks date order, binary branching, shared tip dates, masks and flip bounds.

The cases exercise serial sampling, knot mergers, nested marks, high missingness, a 256-switch edge, remote dates, a bottleneck, recurrent changes, coincident events, pre-root probes, mixed demographic curves and maximum scale. One list serves all three nested prefixes. Cache size and ensemble size govern per-case limits because the number of modes that can be represented and the available choices affect approximation error. Each pooled limit and each size-class maximum was calibrated on this fixed suite at 83.5% utilization, rounding the ceiling upward to four decimals. The 12-case mean is unweighted. No per-case answer keys enter the solver. Margins below apply to this generator and these seeds. Independently regenerated ensembles require new feasibility and discrimination measurements.

## Execution

The pinned upstream traversal carries the nearest marked ancestor through the full dated tree. The repair resolves group ancestors before masking, propagates state along ordered flips and emits joint events to the immutable generic probe. The population implementation integrates inverse size between events. The serial coalescent sweep counts all branches for source and revised density, even where probe events are masked. The solver uses those log ratios and the resulting curves to build five centered Gram matrices and searches nested panels with seeded annealing and exact exchanges. This revision cools further before polishing. The verifier independently intersects paths, splits intervals at knots, integrates attachment and recomputes every feature from its own probabilities. Driver, headers and population and probe sources are hashed before compilation.

ARM64 CPU Docker, two CPUs, network disabled, 3 GiB hard cap, automatic removal. The starter passed make smoke. Fresh oracle containers took {times[0]} and {times[1]} seconds including installation and verification. The 600 s limit gives at least {600/max(times):.1f}× coverage. Slowest oracle case took {max(c['seconds'] for k in runs[:2] for c in res[k]['cases'][:-1]):.3f} s of 30. Maximum container memory.peak over all final runs was {peak} bytes. Both oracle runs matched exactly on all reported errors, penalties and checks. Run bash repair2/check.sh NAME from the authoring directory after building the specified image. Raw records are in repair2/NAME/results.json.

## Control outcomes

The standalone Python implementation runs outside the linked driver. Static ranks by corrected weight after solving both biological operators. Replay64 uses B's original source. Strong uses that same five-axis greedy construction and best single exchanges with revised public scales. Strong256 quadruples starts. Each solves the numerical and index requirements. Counts include the pooled row except for multi-axis regime counts and hard checks.

| Run | Reward | Pass | Fail | Hard failures by format/density/joint/mass/range | Failed rows by L/M/D/C/X | Regimes failing ≥2 axes |
|---|---:|---:|---:|---|---|---:|
"""
for k,r in res.items():
 reward=float((root/k/'reward.txt').read_text())
 assert reward==(k in runs[:2])
 def failures(keys):return '/'.join(str(r['families'][key]['fail']) for key in keys)
 multi=sum(sum(not c['checks'][key] for key in axes)>=2 for c in r['cases'][:-1])
 if k in runs[-3:]:assert multi>=4 and all(r['families'][key]['fail']==0 for key in hard)
 out+=f"| {k} | {reward} | {r['counts']['pass']} | {r['counts']['fail']} | {failures(hard)} | {failures(axes)} | {multi} |\n"
out+="""
## Oracle margins

L/M/D/C/X indicate lineage, marker, dispersion, change and covariance in order. Headroom is 100 × (1 − error / ceiling). Binding rows use the maximum within each class or the pooled mean. Easier individual cases can have larger margins.

| Scope | Oracle values L/M/D/C/X | Headroom L/M/D/C/X |
|---|---|---|
"""
for i,label in enumerate(['F 6–7 below 224','F 8–9 below 224','F 10–11 below 224','F 12 below 224','D ≥ 224','Pooled']):
 vals=list(map(max,zip(*(r['penalties'] for r,c in zip(rows,classes) if c==i))))
 assert all(.76<=v/b<=.85 for v,b in zip(vals,limits[i]))
 out+=f"| {label} | {fmt(vals)} | {' / '.join(map(pct,vals,limits[i]))} |\n"
out+="""
| Exactness check | Worst error | Bound | Headroom |
|---|---:|---:|---:|
"""
for key,l in zip(hard[1:],[2e-8,2e-9,1e-10,1e-12]):
 v=max(r[key] for r in rows[:-1])
 out+=f'| {key} | {v:.9g} | {l} | {pct(v,l)} |\n'
out+="""
Discrete gates have no tolerance. Both runs passed compilation and integrity checks, 12/12 finite output schemas and 12/12 exact panel cardinality, uniqueness and index checks.

| Regime | Oracle headroom L/M/D/C/X | Revised 64-start penalties L/M/D/C/X | Failed axes |
|---|---|---|---|
"""
strong=res['strong_competent_baseline']['cases']
for c,o,s in zip(classes,rows,strong):
 failed=', '.join(k for k in axes if not s['checks'][k]) or 'none'
 out+=f"| {o['name']} | {' / '.join(map(pct,o['penalties'],limits[c]))} | {fmt(s['penalties'])} | {failed} |\n"
(a/'A-REPORT.md').write_text(out)
status=read(a/'A-STATUS.json')
status.update(status='ready_for_b',wrong_controls_failed=len(runs)-2,strong_baseline_failed_regimes=sum(not c['passed'] for c in strong[:-1]))
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
