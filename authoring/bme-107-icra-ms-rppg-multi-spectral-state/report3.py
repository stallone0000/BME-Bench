from pathlib import Path
import json,re,datetime,hashlib
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
d=a/'repair3'
axes='pulse increment contrast response rate change'.split()
controls='nop standalone_bypass decoupled_or_static strong_competent_baseline adaptive_harmonic'.split()
def read(p):return json.loads(p.read_text())
def indexed(r):return {c['name']:c for c in r['cases']}
def result(p):return read(p/'results.json')
def log(p,k):return int(re.search(k+r' (\d+)',(p/'output.log').read_text())[1])
def reward(p):return float((p/'reward.txt').read_text())
native=next((d/'harbor/repaired').glob('*/verifier'))
trial=read(native.parent/'result.json')
assert trial['exception_info'] is None and trial['verifier_result']['rewards']['reward']==1
times=trial['verifier']
duration=(datetime.datetime.fromisoformat(times['finished_at'])-datetime.datetime.fromisoformat(times['started_at'])).total_seconds()
ref=result(d/'oracle1')
rows=indexed(ref)
for loc in [d/'oracle_frozen',d/'oracle1',d/'oracle2',native]:
 r=result(loc)
 assert r['counts']==dict(total=155,**{'pass':155},fail=0) and reward(loc)==1
 assert [c['errors'] for c in r['cases'] if 'errors' in c]==[c['errors'] for c in ref['cases'] if 'errors' in c]
 assert 0<r['peak_kib']<3*1024**2
for name in ['oracle1','oracle2','oracle_frozen',*controls]:
 assert log(d/name,'peak_bytes')<=3*1024**3
for entry in (a/'independent-freeze.sha256').read_text().splitlines():
 digest,f=entry.split()
 p=d/'frozen-verify.py' if f=='verify.py' else t/'tests'/f
 assert hashlib.sha256(p.read_bytes()).hexdigest()==digest
lines=['''# Role A repair and acceptance

The previous frozen Harbor result missed pooled rate and half-second change at 0.1335365754496568 and 0.1629749740837936 bpm. The replacement passed 155/155 checks under the original independent freeze before any recalibration. The new pooled errors are 0.01284847530213852 and 0.01853473528293318 bpm, below the requested 0.08925 and 0.11985. The original ceilings would leave excessive slack. All twelve ceilings were subsequently tightened in the contract and verifier. The independent generator, seeds, worker, scoring equations, verifier launcher and stock files remain unchanged. The original verifier and contract are in repair3. This supersedes earlier workload and margin summaries.

## Execution path

Each clip supplies 160 registered 30 Hz RGB and NIR tile frames. The two cameras have distinct drifting exposure histories. The optical inverse jointly estimates regional pulsation and illumination from log density, suppresses spatial glare and outliers, and propagates camera-specific precision matrices into the exposure fit. A regularized deconvolution initializes common phase. The prior solution smoothed the phase twice using natural splines and approximated regional delays to first order. Differentiation made the result sensitive to smoothing under concurrent modulation.

The repaired solver models rate as a trend plus smooth components spanning the public modulation band. It integrates them into phase, compresses the basis by singular value decomposition and evaluates it at each bed's delayed clock. The fit also estimates gain splines, four delays and harmonic quadratures through both shutters. The rate method refits the restored waves with identity exposure and higher precision, then differentiates common phase analytically at the mean arrival clock. It consumes pulse alone as permitted. It has no case lookup, hidden frequency list or cross-clip cache.

The scorer renders both restored and clean pulse fields through the trusted upstream normalization, 3-D stems, spectral conditioning, four temporal and channel scan blocks and differential head. Response correlation is independently binding. The model also runs between the two workspace calls. The instrument is protected by syntax and byte checks and the worker checks state and input integrity. The private parity run matched 376 checkpoint entries and had maximum relative L2 discrepancy 4.224e-7 over three paired inputs. See PROVENANCE.md and parity.log. These are simulated engineering tolerances with no clinical validity claim.

## Final quantitative gates

Headroom is 100 × (1 − error / ceiling). The largest three-clip mean per axis bounds all 16 regimes. Values are displayed rounded. The gate uses unrounded float64 values.

| Axis | Pooled | Limit | Margin | Worst regime | Mean | Limit | Margin |
|---|---:|---:|---:|---|---:|---:|---:|''']
contract=(t/'environment/CONTRACT.md').read_text().split('|---|---|---:|---:|')[1].strip().splitlines()
for axis,line in zip(axes,contract,strict=False):
 candidates=[c for c in rows.values() if c['name'].endswith('/'+axis) and not c['name'].startswith('pooled/')]
 assert len(candidates)==16
 worst=max(candidates,key=lambda c:c['value'])
 pooled=rows['pooled/'+axis]
 assert [float(x) for x in line.split('|')[-3:-1]]==[pooled['limit'],worst['limit']]
 def cells(c):
  x,y=c['value'],c['limit']
  h=100*(1-x/y)
  assert 15<=h<=24
  return f'{x:.11g} | {y:.8f} | {h:.3f}%'
 lines.append(f"| {axis} | {cells(pooled)} | {worst['name'].split('/')[0]} | {cells(worst)} |")
lines.append('''
## Clean runs and hard gates

All 48 clip checks, three bitwise replays, integration, execution, 96 regime and six pooled checks passed on every oracle run. Clip checks cover shapes, floating types, finiteness, per-bed variation, pulse range, rate range and immutability. All four oracle records agree exactly on every clip error. The independent audit recomputed the common phase derivative and both rate metrics on 48 clips. See repair3/audit.log. Both starter and installed solution passed the single flat-field smoke test.

| Run | Reward | Checks passed | Verifier s | Sampled peak PSS KiB | Cgroup peak bytes |
|---|---:|---:|---:|---:|---:|''')
for name in ['oracle_frozen','oracle1','oracle2']:
 p=d/name
 sec=log(p,'elapsed_ns')/1e9
 assert sec<=120
 lines.append(f"| {name} | 1.0 | 155 | {sec:.6f} | {result(p)['peak_kib']} | {log(p,'peak_bytes')} |")
lines.append(f"| Harbor 0.28.0 | 1.0 | 155 | {duration:.6f} | {result(native)['peak_kib']} | — |")
assert duration<=120
slow=max(duration,*[log(d/n,'elapsed_ns')/1e9 for n in ['oracle1','oracle2']])
lines.append(f'''
The 600 s timeout gives {600/slow:.2f}× the slowest final oracle time. Direct ARM64 Docker runs used two CPUs, no network, no GPU and a 3 GiB memory and swap cap. Harbor ran the same task with the declared 4096 MiB allocation. PSS is sampled. Direct Docker runs also report the kernel cgroup high-water mark.

## Private controls

| Control | Reward | Passed | Failed including skipped | Skipped | Failed pooled axes | Regimes failing ≥2 axes |
|---|---:|---:|---:|---:|---|---:|''')
for name in controls:
 p=d/name
 r=result(p)
 assert reward(p)==0
 c=r['counts']
 failed=[x['name'] for x in r['cases'] if not x['pass'] and 'value' in x]
 pooled=[f.split('/')[1] for f in failed if f.startswith('pooled/')]
 n=sum(sum(f.startswith(k+'/') for f in failed)>=2 for k in r['families'] if k!='pooled')
 if name=='strong_competent_baseline':
  assert n>=4 and len(pooled)>=2
  strong=n
 lines.append(f"| {name} | 0.0 | {c['pass']} | {c['fail']} | {sum(x.get('skipped',False) for x in r['cases'])} | {', '.join(pooled) or 'unreached'} | {n} |")
lines.append('''
The untouched starter and unconnected standalone optical module both fail pulse variance. The static control demixes and bandpasses before selecting one spectral rate. The strong baseline uses seven robust spatial fits, inverse-variance fusion through both shutters, third-difference regularization and a sliding three-harmonic chirp fit with spline interpolation. The additional adaptive control uses phase demodulation, local harmonic regression through the camera operators and smoothed phase derivatives. Skipped checks do not count as numerical failures.

Run gate3.sh from this directory with the run names as arguments after building the named development image. All measured results are under repair3, including the native Harbor trial. The oracle_frozen record predates tightening. Reproduction of its exact limits requires the preserved frozen verifier. PUBLIC-HANDOFF.md lists the public hashes.''')
(a/'A-REPORT.md').write_text('\n'.join(lines)+'\n')
status=read(a/'A-STATUS.json')
status.update(status='ready_for_b',wrong_controls_failed=len(controls),strong_baseline_failed_regimes=strong)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
