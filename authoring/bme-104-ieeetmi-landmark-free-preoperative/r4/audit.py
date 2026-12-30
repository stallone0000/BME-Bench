import os,json,re,hashlib,math,subprocess
from pathlib import Path
t=Path(os.environ['t'])
r=Path('r4')
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
files=sorted(p for p in t.rglob('*') if p.is_file())
assert all(not p.is_symlink() for p in t.rglob('*'))
assert (r/'freeze.sha256').read_text()==''.join(f'{digest(p)}  ./{p.relative_to(t)}\n' for p in files)
bad=r'zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun|github|gitlab|arxiv|biorxiv|doi.org|junzastar|self-p2ir|2504.15152|IEEE|Landmark-Free|Zhou|Bingchen|Jialun|Pheng|Jing Qin|Kai Wang'
for p in files: assert not re.search(bad,p.read_text(),re.I),p
public=[p for p in files if p.parent==t or t/'environment' in p.parents]
assert len(public)==10
Path('PUBLIC-HANDOFF.md').write_text('''# Round 4 public handoff

All public files are listed below with SHA-256 relative to the task root. The Day-1 review and whole-tree scan found zero provenance or anonymity leaks. The image contains the fixed CPU registration runtime, method stubs, contract and one interface smoke check. Verifier, solution and private materials stay outside the build context.

```
'''+''.join(f'{digest(p)}  {p.relative_to(t)}\n' for p in public)+'```\n')
for name in ['engine.py','models/operators.py','models/__init__.py']:
 assert digest(t/'tests'/name)==digest(t/'environment'/name)
assert digest(t/'environment/models/operators.py')==(r/'integrity.log').read_text().split()[0]
for a,b in [('strong_competent_baseline','strong'),('harmonic-b3','harmonic')]:
 subprocess.run(['diff','-qr','a-controls/'+a,'b-controls/round3/'+b],check=True)
print('Source checks passed',flush=True)
keys=['initial','material','bed','lift','strain','increment']
contract=(t/'environment/CONTRACT.md').read_text()
limits=[[float(x) for x in line.split('|')[2:5]] for line in contract.splitlines()[-8:] if line.startswith('| ')][-6:]
runs=['dev','repeat','fresh','fresh2','nop','standalone_bypass','decoupled_or_static','harmonic-b3','strong_competent_baseline','three-probe']
results={}
for i,label in enumerate(runs):
 path=r/('final-'+label)
 d=json.loads(path.with_suffix('.json').read_text())
 log=path.with_suffix('.log').read_text()
 out=results[label]=dict(d)
 out.update({k:float(re.search('^'+k+r'=([\d.]+)',log,re.M)[1]) for k in ('elapsed_ms','peak_bytes','reward')})
 out['working']=d['peak_bytes']
 assert out['peak_bytes']<3*1024**3
 assert out['reward']==(i<4)
 print(label,d['counts'],out['elapsed_ms'],flush=True)
 if i in (4,5):continue
 assert d['counts']['total']==308
 frames=[x['metrics'] for x in d['cases'] if 'metrics' in x]
 assert len(frames)==120 and all(x['pass'] for x in d['cases'] if 'value' not in x)
 byname={x['name']:x for x in d['cases']}
 out['means']=[]
 for j,n in enumerate((120,12,6)):
  rows=[]
  for k in range(120//n):
   row=[]
   for h,key in enumerate(keys):
    val=math.fsum(f[h] for f in frames[n*k:n*(k+1)])/n
    check=byname[f'{n} frames {k} {key}']
    assert abs(check['value']-val)<1e-12 and check['maximum']==limits[h][j] and check['pass']==(val<=limits[h][j])
    row.append(val)
   rows.append(row)
  out['means'].append([max(col) for col in zip(*rows)])
  if n==12:
   out['miss']=[[key for h,key in enumerate(keys) if row[h]>limits[h][j]] for row in rows]
 if i<4: assert all(c["value"]<=.85*c["maximum"] for c in d["cases"] if "value" in c)
 if i>=8: assert sum(len(m)>=2 for m in out['miss'])>=4
for a,b in [('dev','repeat'),('fresh','fresh2')]:
 assert results[a]['cases']==results[b]['cases']
assert results['dev']['cases']!=results['fresh']['cases']
margins=[100*(1-results[x]['means'][j][h]/limits[h][j]) for x in runs[:4] for j in range(3) for h in range(6)]
print('Margins',min(margins),max(margins))
assert min(margins)>=15 and max(margins)<=24
wall=max(results[x]['elapsed_ms'] for x in runs[:4])/1000
assert wall<=120
lines=[]
add=lines.append
add('''# Round 4 registration repair

## Failure and repair

Role B's archived strong estimator passed all 308 comparisons on the old independent suite. It could propagate the final exposed phase without learning how the patient responded to load. Its largest matched error ratio of 1.034685 could not separate it from an oracle with 15% headroom. The material, bed, lift and strain ceilings are unchanged.

In the revised phantom a patient's two traction directions have a fixed, unknown orthogonal response in three phase coordinates. The phase at an acquisition includes the preceding load response. The first acquisition starts unloaded. Changes in that response combine with pressure, motion, the bed and a common phase advance. The effect of load changes telescopes, so the two independent unit probes identify the two directions relative to the unloaded acquisition. The last exposed phase alone cannot identify either the unloaded phase or both directions. The full-turn separation guarantee excludes an alternative of the same norm. If any turn index has magnitude two or more, the triangle inequality gives norm at least 4π − 4.25, so the fixture check covers all relevant alternatives.

This preserves the exposed bed and sampling quality. In covered views the quadratures lie in the span of the visible displacement modes, but their extensions into hidden tissue differ. A wrong decomposition can have good visible lift and poor material accuracy. The suite retains oblique views, extreme scale, dropout, spikes, tool coverage, rapid motion, calibration drift, decoys, reversal and combined stress. Two patients per regime each contribute three exposed and three covered acquisitions. The initial ceiling follows the rigid placement floor of these meshes. The increment ceiling follows the changed inter-epoch wave correlation. Both were calibrated on development and pilot data before the fresh draw.

## Execution and oracle

The fixed adapter lifts depth and computes bidirectional confidence. It recovers the proper rigid pose from the submitted nominations and weights, then composes the corrected rotation and gated two-level warp. The verifier checks the fixed bytes and replays the registration with its own state from numeric packets. Re-extracting the pinned operators matched the released SHA-256 in r4/integrity.log. PROVENANCE.md records the paper and source boundaries. Only synthetic registration is tested. The phase response is a benchmark extension with no clinical validation.

The reference fits the two exposure geometries jointly with sensor bias, rate and scale. It starts from descriptor hypotheses and robust local blends, then uses sparse surface constraints during initialization and full-resolution constraints with descriptor derivatives for refinement. It estimates bed compliance from nonlinear force and relaxation history. It fits wave quadratures on exposed tissue, resolves full turns using unit-load response magnitude, projects the fitted directions onto orthogonal columns and estimates the common phase on the circle. Covered views use the transported response before estimating visible motion. It uses no private labels, seed IDs or future observations.

## Docker verification

Run bash r4/verify.sh from this authoring directory. Set t to the absolute task directory and run python3 r4/audit.py to check the receipts. The exact ARM64 image tag and mounts are in r4/trial.sh. The smoke run confirmed UID 0. The estimator runs as UID 65534 with networking disabled, two CPU cores, no GPU and zero VRAM. All tests enter the disposable containers separately from the image. Times include installation and test.sh. The peak column uses the cgroup high-water mark. The worker and replay memory gate uses anonymous, shared and kernel bytes.

| Run | Reward | Passed | Failed | Wall s | Peak bytes |
|---|---:|---:|---:|---:|---:|''')
for label in runs:
 d=results[label]
 add(f"| {label} | {d['reward']} | {d['counts']['pass']} | {d['counts']['fail']} | {d['elapsed_ms']/1000:.3f} | {int(d['peak_bytes'])} |")
add(f'''
The 600 s verifier budget is {600/wall:.2f} times the slowest oracle. Four runs passed all 120 geometry checks, execution and memory plus 186 continuous comparisons each. Both pairs produced identical frame scores and decisions. The private audit recomputed every mean from the frame vectors to within 1e-12. Development uses 718419 and the independent draw uses {(r/'fresh.seed').read_text().strip()}, each with a patient stride of 103. The independent draw was generated after selecting the thresholds. Its clean reference was checked against the acquisition guarantees before oracle scoring. The fresh run changes only the base seed in the streamed tests. The exact-command strain maxima across patients were 0.268541% and 0.268500%. Increment maxima were 0.105616 and 0.102674 mm rounded up. See r4/cal.log, r4/fresh-cal.log and r4/final-floor.log. After removing active displacement, translation and sensor columns the minimum normalized singular value of the six exposed quadrature fields exceeded 0.329 across both suites.

## Accuracy

Every one of the 186 comparisons per oracle run had at least 15% headroom. Each entry gives the pooled mean or largest group mean. Margins use 100 × (1 − error / ceiling). Strain is in percent and other errors are in mm. The two right columns show the archived single-probe and new three-probe controls.

| Scope | Metric | Ceiling | Dev | Margin | Fresh | Margin | Single | Three |
|---|---|---:|---:|---:|---:|---:|---:|---:|''')
for j,scope in enumerate(['Pool','Regime','Patient']):
 for h,key in enumerate(keys):
  lim=limits[h][j]
  x,y,z,w=[results[label]['means'][j][h] for label in ['dev','fresh',*runs[-2:]]]
  add(f'| {scope} | {key} | {lim} | {x:.8f} | {100*(1-x/lim):.2f}% | {y:.8f} | {100*(1-y/lim):.2f}% | {z:.8f} | {w:.8f} |')
add('''
## Control interpretation

Nop reaches the missing method and the separate SVD program replaces the fixed engine. Both abort on the first execution check. Static fits a robust rigid pose with zero deformation. Harmonic and strong are byte-identical copies of B's archived harmonic and single-probe implementations. The additional three-probe control uses the full joint numerical solver with all three exposed fits, minimum-angle circular differences, orthogonal projection and circular averaging. It estimates the new response but misses full rotations. All four numerical controls complete the full replay and pass the geometry, execution and memory checks. The table lists failed regime means for the two strongest controls.

| Regime | Single | Three |
|---|---|---|''')
for name,m,n in zip(list(results['dev']['families'])[:10],results[runs[-2]]['miss'],results[runs[-1]]['miss']):
 add(f"| {name} | {', '.join(m)} | {', '.join(n)} |")
add('\nThe final receipts are r4/final-*.json and their matching logs. The source manifest is r4/freeze.sha256. Earlier unprefixed receipts are calibration runs.')
Path('A-REPORT.md').write_text('\n'.join(lines)+'\n')
status=json.loads((r/'status-r3.json').read_text())
status.update(round=4,wrong_controls_failed=6,strong_baseline_failed_regimes=sum(len(m)>=2 for m in results[runs[-2]]['miss']),oracle_verify_sec=wall,headroom_percent=[min(margins),max(margins)],development_seed=718419,validation_seed=int((r/'fresh.seed').read_text()),manifest='r4/freeze.sha256')
status['real_system_mechanisms'].append('patient-specific load response of partially observed tissue waves')
Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
