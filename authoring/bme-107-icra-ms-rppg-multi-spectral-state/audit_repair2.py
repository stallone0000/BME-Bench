from pathlib import Path
import json,re
a=Path(__file__).resolve().parent
t=a.parent.parent/'tasks'/a.name
base=a/'repair2'
def read(n):
 return json.loads((base/n/'results.json').read_text())
def quality(n):
 return {c['name']:c for c in read(n)['cases'] if c['name']!='memory'}
def metrics(n):
 return {k:v for k,v in quality(n).items() if 'value' in v}
def failed(n):
 return [k.split('/') for k,c in metrics(n).items() if not c['pass']]
strong='strong_competent_baseline'
runs=['oracle1','oracle2','nop','standalone_bypass','decoupled_or_static',strong,'adaptive_harmonic']
assert (a/'b-controls/classical.py').read_bytes()==(a/'a-controls'/strong/'method.py').read_bytes()
assert quality('oracle1')==quality('oracle2')
for old,new in [('oracle_original','oracle1'),('independent',strong)]:
 assert read(old)['counts']['pass']==117
 for key,c in quality(old).items():
  if 'errors' in c: assert c==quality(new)[key]
axes=[k.split('/')[1] for k in metrics('oracle1') if k.startswith('pooled/')]
rows=[list(map(float,line.split('|')[3:5])) for line in (t/'environment/CONTRACT.md').read_text().splitlines() if re.search(r'\| 0\.\d+ \| 0\.\d+ \|$',line)]
assert len(rows)==len(axes)==6
out=['''# Role A repair and Docker verification

The original independent estimator reproduced 117/117 with reward 1.0. The revised suite keeps all 36 original clips. Their individual six-error vectors matched exactly for both the oracle and the independent estimator. Four additional families each add three draws with a second rate oscillation. They stress changing exposure timing and width, moving regional outages, faster rate modulation and combined visibility loss. The original families cover wander, acceleration, red loss, infrared rescue, glare, stagger, occlusion, fast and slow flow, noise heterogeneity, interference and combined artifacts. All draws use a fixed seed, family and replicate. The oracle was unchanged.

## Execution path

The worker calls the edited loader and reader in sequence. The parent checks their syntax outside the two bodies, checks the scan and calibration, and evaluates paired clean and reconstructed optical sequences through trusted source. Both modalities pass through the original difference transform, 3-D feature extraction, physiological-band affine modulation, shared temporal scans, complex frequency mixing, bidirectional channel scans and waveform head. The reader response independently binds the score even if a tracker uses only the restored field. The CPU port matched all 376 state entries and had relative L2 error below 4.23e-7 on three paired inputs in parity.sh.

The reference profiles illumination and regional precision with robust spatial weights, solves a coupled shutter inverse, then fits phase, transit offsets, envelopes and harmonics in exposure coordinates. Estimating instantaneous rate from the restored morphology competes with preserving increments and regional contrast through observation gaps. Ground truth stays in the grader. No training, GPU or network access is required.

## Continuous locks

Headroom is 100 × (ceiling − error) / ceiling. Worst is the maximum of the 16 three-clip means on each axis. All 48 clips contribute equally to the pooled mean. The limits are fixed in the public contract and verifier.

|Axis|Pooled|Limit|Margin|Worst regime|Error|Limit|Margin|Independent pooled|
|---|---:|---:|---:|---|---:|---:|---:|---:|''']
m=metrics('oracle1')
for axis,(pool,limit) in zip(axes,rows):
 k='pooled/'+axis
 v=m[k]['value']
 group={n:c for n,c in m.items() if n.endswith('/'+axis) and n!=k}
 assert len(group)==16 and all(c['limit']==limit for c in group.values()) and m[k]['limit']==pool
 name=max(group,key=lambda n:group[n]['value'])
 w=group[name]['value']
 for x,y in [(v,pool),(w,limit)]:assert .15<=1-x/y<=.24
 out.append(f"|{axis}|{v:.9f}|{pool}|{100*(1-v/pool):.2f}%|{name.split('/')[0]}|{w:.9f}|{limit}|{100*(1-w/limit):.2f}%|{metrics(strong)[k]['value']:.9f}|")
out.append('''
## Clean Docker runs

Each run used a new network-disabled ARM64 container with two CPUs, 3 GiB cgroup memory and automatic removal. The verifier timeout is 600 s. Peak bytes come from the cgroup. The separate verifier memory check samples parent and worker RSS. The 153 checks comprise integration, 48 physical and interface checks, one exact replay, memory, 96 regime limits and six pooled limits. Discrete gates require full compliance. Early failures show checks actually executed.

|Run|Reward|Passed|Failed|Pooled failures|Failed regimes|Seconds|Peak bytes|
|---|---:|---:|---:|---:|---:|---:|---:|''')
for i,n in enumerate(runs):
 d=read(n)['counts']
 log=(base/n/'output.log').read_text()
 seconds=int(re.search(r'elapsed_ns (\d+)',log)[1])/1e9
 peak=int(re.search(r'peak_bytes (\d+)',log)[1])
 reward=float((base/n/'reward.txt').read_text())
 assert reward==float(i<2) and peak<3*2**30
 if i<2:assert d['pass']==153 and seconds<=120
 f=failed(n)
 regs={g for g,x in f if g!='pooled'}
 if i>=5:assert len(regs)>=4 and len({x for g,x in f if g!='pooled'})>=2
 nums=f"{sum(g=='pooled' for g,x in f)}|{len(regs)}" if metrics(n) else '—|—'
 out.append(f"|{n}|{reward}|{d['pass']}|{d['fail']}|{nums}|{seconds:.3f}|{peak}|")
out.append('''
The two oracle runs matched on every clip and numerical check. The starter and standalone file left the zero-variance loader in place. The static control uses instantaneous weighted demixing, bandpass filtering and a single spectral rate. The primary strong control is the byte-identical independent classical estimator with robust regression, inverse-variance shutter inversion and local three-harmonic chirp fitting. The additional adaptive control uses full regional precision, iterative phase tracking and local shutter-aware harmonic fits.

## Independent control failures

|Regime|Failed axes|
|---|---|''')
f=failed(strong)
for name in dict.fromkeys(g for g,x in f):
 out.append('|'+name+'|'+', '.join(x for g,x in f if g==name)+'|')
out.append('''
Rebuild the task environment with the image tag in gate.sh. Run `bash gate.sh oracle1 oracle2 nop standalone_bypass decoupled_or_static strong_competent_baseline adaptive_harmonic` and `python3 audit_repair2.py` from the private authoring directory. The repair2 directory holds the original reproductions, final results, timing and resource logs. The earlier independent B report describes the pre-repair version.''')
(a/'A-REPORT.md').write_text('\n'.join(out)+'\n')
p=a/'A-STATUS.json'
s=json.loads(p.read_text())
s.update(status='ready_for_b',wrong_controls_failed=len(runs)-2,strong_baseline_failed_regimes=len({g for g,x in f if g!='pooled'}))
p.write_text(json.dumps(s,indent=2)+'\n')
