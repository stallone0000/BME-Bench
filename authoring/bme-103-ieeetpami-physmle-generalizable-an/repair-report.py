from pathlib import Path
import ast,json,datetime,re
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
def read(name):
    lines=(a/'runs'/f'{name}.log').read_text().splitlines()
    return json.loads(lines[-1]),dict(line.split('=',1) for line in lines[-4:-1])
def data(r):
    return {c['name']:c for c in r['cases']}
def limits(path):
    return [ast.literal_eval(row) for row in re.findall(r'^(?:pool|limits|caps)=np.array\((.*)\)',path.read_text(),re.M)]
lim=limits(t/'tests/judge.py')
old=limits(a/'runs/frozen/tests/judge.py')
oracle=data(read('oracle1')[0])
def scores(r):
    return {k:c for k,c in data(r).items() if k!='memory'}
for name in ['oracle1','oracle2','oraclefreeze1','oraclefreeze2']:
    r,m=read(name)
    assert r['counts']['pass']==77 and scores(r)==scores(read('oracle1')[0]) and m['reward']=='1.0'
print('''# Role A repair verification

## Frame alignment repair

Only environment/CONTRACT.md changed in the task. Both phase increments end at their indexed frame, including frame zero. The updated contract defines both recurrences in cycles, the same-frame respiratory modulation and the exact first and last rate indices in each average. This resolves the one-frame ambiguity in B-REPORT.md. No labels, thresholds, solver or verifier code changed in this repair.

In the rebuilt ARM64 image, check-phase.py compared successive phase differences against ending-frame rates and independently calculated both mean rates from phase endpoints at all 1,260 centers. Both checks passed within 1e-9 per minute. The public smoke passed in the same container. See runs/phase-check.log. The oracle1, oracle2 and four control rows below are fresh Docker runs. The frozen runs and Harbor results document the previous calibration.

## Cycle tracking and upstream execution

The previous solver joined the optical samples across tracking outages with straight lines. A gap spanning a heartbeat could erase a crest and shift a six-second rate by 10 bpm. The repaired solver excludes low-precision frames from demodulation and harmonic regression. A continuously integrated spectral ridge carries phase through the gap. A shared three-harmonic pulse shape and local quadratic corrections jointly estimate amplitude and phase using reliable samples on both sides. Peak interpolation and all measurement heads are unchanged. No label, record identity or outage schedule enters either stage.

The solution installs both methods in the cleaned source. Each packet runs through camera.run, the pinned MLoraLinear projection, three gated rank-one experts, robust chromatic regression with affine nuisance fields, and the coupled vital-sign heads. Respiratory estimation combines beat-clock and amplitude modulation. Oxygen estimates use calibrated red/blue pulsatility. The worker verifies nine distinct calls, including the measurement head. The judge checks the frozen source prefixes and computes the standardized P_loss3 formula independently. The simulation covers 60 one-minute optical records and 1,260 centers. This tests phantom inference only.

## Direct Docker replay

The public smoke passed. The four original failures now have matching crest counts. See runs/replay.log.

| Record | Center | Clean / recovered | Target bpm | Estimate bpm | Record max error |
|---|---:|---:|---:|---:|---:|''')
for line in (a/'runs/replay.log').read_text().splitlines()[1:]:
    n,i,c,b,p,x,y,e=line.split()
    print(f'| {n}/{i} | {c} | {b} / {p} | {float(x):.6f} | {float(y):.6f} | {float(e):.6f} |')
print('''
## Verification and calibration

During the previous repair, the original B suite was preserved under runs/frozen/tests with digests in b-controls/frozen.sha256. The final solver passed it twice before recalibration. Its large margins and the strong control’s single failed center required tightening. Only the three numerical limit vectors and their published table changed. The generator, seeds, labels, worker, formulas, check count and resource limits are identical. All per-record scores agree exactly across both pairs of clean Docker runs.

Native Harbor 0.28.0 evidence is under synth/a-repair-jobs in directories with the following suffixes.

| Suffix | Pass | Reward | Exceptions | Verifier seconds | Timeout multiple | Sampled RSS bytes |
|---|---:|---:|---:|---:|---:|---:|''')
for suffix in ['final-frozen','calibrated']:
    job=a.parents[1]/'synth/a-repair-jobs'/f'{a.name}-oracle-{suffix}'
    trial=next(job.glob('*/verifier/results.json'))
    r=json.loads(trial.read_text())
    meta=json.loads((trial.parents[1]/'result.json').read_text())
    assert scores(r)==scores(read('oracle1')[0]) and meta['exception_info'] is None and float((trial.parent/'reward.txt').read_text())==1
    times=meta['verifier']
    sec=(datetime.datetime.fromisoformat(times['finished_at'])-datetime.datetime.fromisoformat(times['started_at'])).total_seconds()
    print(f"| {suffix} | 77/77 | 1.0 | 0 | {sec:.3f} | {600/sec:.1f}× | {data(r)['memory']['peak_bytes']} |")
print('''
## Continuous limits

Margin equals 100 × (limit − error) / limit. Each regime and center row uses the largest observed error across its scope. The same errors passed the original limits.

| Scope | Metric | Original limit | Final limit | Error | Final margin |
|---|---|---:|---:|---:|---:|''')
axes=['Waveform','Optical','Crest ms','HR bpm','RR breaths/min','Sat points']
for j,(scope,key) in enumerate(zip(['Pool','Worst regime','Worst center'],['errors','worst','centers'])):
    for axis,o,l,v in zip(axes[-len(lim[j]):],old[j],lim[j],oracle['pool'][key]):
        margin=100*(1-v/l)
        assert 15<=margin<=24
        print(f'| {scope} | {axis} | {o} | {l} | {v:.9f} | {margin:.2f}% |')
print('''
## Docker gate

Each clean run uses two CPUs, no network, a 3 GiB cgroup and no GPU. The 77 checks include 60 records with all center caps, 12 regime checks, the pool, source integrity, exact repeatability, worker exit and memory. Invalid executions stop early. The hard type, shape, finite-value, spacing and physiological bounds pass on every oracle record. Binary checks have no percentage margin.

| Variant | Passed | Failed | Reward | Seconds | Peak cgroup bytes |
|---|---:|---:|---:|---:|---:|''')
for name in ['oraclefreeze1','oraclefreeze2','oracle1','oracle2','nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']:
    r,m=read(name)
    assert float(m['reward'])==name.startswith('oracle')
    print(f"| {name} | {r['counts']['pass']} | {r['counts']['fail']} | {m['reward']} | {int(m['verify_ns'])/1e9:.3f} | {m['peak_bytes']} |")
print('''
The untouched workspace and the independent estimate module leave the required reconstruction missing. Static reconstruction applies separate per-color affine rejection and fixed bandpass filtering. The strong implementation uses whitened contrasts, seven robust joint spatial fits, confidence-weighted color fusion, adaptive filtering, interpolated crests, a cubic clock and combined modulation spectra. Its failed regime means follow. Per-record maxima and exact unrounded results are in runs/strong_competent_baseline.log.

| Regime | Exceeded limits with observed values |
|---|---|''')
failed=[]
for n,c in data(read('strong_competent_baseline')[0]).items():
    if '/' in n or n=='pool' or c['pass']:continue
    bad=[f'{k} {x:.8f}' for k,x,l in zip(axes,c['errors'],lim[1]) if x>l]
    print(f"| {n} | {', '.join(bad)} |")
    failed.append(len(bad))
assert sum(x>=2 for x in failed)>=4
status=json.loads((a/'A-STATUS.json').read_text())
status.update(status='ready_for_b',strong_baseline_failed_regimes=len(failed))
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
