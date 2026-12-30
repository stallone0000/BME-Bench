import json, re, hashlib
from pathlib import Path
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
def read(name):
    path=a/'results'/name
    data=json.loads((path/'results.json').read_text())
    log=(path/'output.log').read_text()
    data['reward']=(path/'reward.txt').read_text().strip()
    data['seconds']=int(re.search(r'elapsed_ns (\d+)',log)[1])/1e9
    data['bytes']=int(re.search(r'peak_bytes (\d+)',log)[1])
    data['axes']={(r['family'],r['name']):r for r in data['cases'] if 'value' in r}
    return data
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
runs=['oracle_frozen','oracle1','oracle2']+controls
data={n:read(n) for n in runs}
o=data['oracle1']
for n,d in data.items():
    assert d['reward']==('0.0' if n in controls else '1.0')
    assert d['bytes']<3*1024**3
    if n not in controls:
        assert d['counts']['pass']==117 and d['seconds']<120
        assert [r['errors'] for r in d['cases'] if 'errors' in r]==[r['errors'] for r in o['cases'] if 'errors' in r]
        assert [r['value'] for r in d['axes'].values()]==[r['value'] for r in o['axes'].values()]
axes=[k for g,k in o['axes'] if g=='pooled']
groups=list(dict.fromkeys(g for g,k in o['axes'] if g!='pooled'))
assert len(groups)==12 and len(axes)==6
strong=data[controls[-1]]
def misses(d,g):
    return [k for k in axes if not d['axes'][g,k]['pass']]
bad=[g for g in groups if len(misses(strong,g))>=2]
assert len(bad)>=4
for f in (a/'b-final.sha256').read_text().splitlines():
    h,n=f.split()
    p=t/'tests'/n
    if n=='verify.py':
        old=a/'frozen-verify.py'
        assert [i for i,(x,y) in enumerate(zip(old.read_text().splitlines(),p.read_text().splitlines(),strict=True)) if x!=y]==[10,11]
        p=old
    assert hashlib.sha256(p.read_bytes()).hexdigest()==h
header=(a/'A-REPORT.md').read_text().split('## Scope and real execution')[1].split('## Reconstruction and controls')[0]
lines=['# Role A repair verification','',f'**Ready for B.** All seven local failures cleared on the frozen suite. Pooled response error fell from 0.051419 to 0.02445826, giving 58.55% headroom under the prior 0.059 limit. All twelve ceilings were subsequently tightened. The stronger local tracking control fails at least two axes in {len(bad)} regimes. No frontier agent trial was run.','','## Scope and real execution'+header.strip('\n').join(['\n','\n'])]
lines.append('''## Reconstruction and controls

Independent camera regressions had allowed broad coherent reflections to distort the initial illumination fit. The repair pools clipped, noise-standardized residuals across registered bands starting on the first iteration. Spatial smoothing is normalized for missing measurements and has no temporal extent. Robust individual sample weights handle sporadic corruption. Each camera retains its own illumination fit, exposure history and regional precision. The oracle jointly inverts the shutters and fits a common smooth phase, transit delays, regional gains and three harmonics. The weaker third harmonic receives stronger phase-neutral regularization to reduce differential response sensitivity under poor visible SNR. The rate hook estimates phase velocity from the restored field. All parameters apply globally. No regime identifiers or truth enter the solver.

The untouched and standalone controls leave the upstream hooks unchanged. Both produce zero regional variance on the first call. The latter installs the full repaired inversion module independently. The static control combines inverse-variance optical demixing, a zero-phase bandpass and a constant spectral peak. The strong control now shares the repaired spatial fit and joint shutter initializer. It refines local phase by iterative demodulation, fits three harmonics through the exposure operators with full regional precision and differentiates smoothed phase. Both numerical controls must finish all clips and replay.

## Docker runs

Each clean ARM64 container used two CPUs, no network, no GPU, a 3 GiB memory and swap ceiling and automatic removal. Time covers test.sh. Peak bytes come from the container cgroup. The verifier also samples combined process RSS independently. The first run used the frozen B verifier. Only the two threshold arrays changed for the final runs. All 216 per-clip errors and 78 aggregates match exactly across the three runs.

| Run | Reward | Passed | Failed | Total | Seconds | Peak bytes |
|---|---:|---:|---:|---:|---:|---:|''')
for n,d in data.items():
    c=d['counts']
    lines.append(f"| {n} | {d['reward']} | {c['pass']} | {c['fail']} | {c['total']} | {d['seconds']:.6f} | {d['bytes']} |")
slow=max(data[n]['seconds'] for n in runs[:3])
lines.append(f"""
The 600 s timeout is {600/slow:.2f} times the slowest oracle duration. Each oracle passed the source and calibration check, 36 clip interface checks, the exact replay and the resource check. The 78 numeric checks use unrounded values. Discrete checks are mandatory with zero failures allowed.

## Binding margins

Headroom is 100 × (1 − error / ceiling). Each local row uses the maximum of twelve regime means. Rates and half-second changes are in bpm.

| Axis | Pooled | Limit | Margin | Worst regime | Error | Limit | Margin |
|---|---:|---:|---:|---|---:|---:|---:|""")
for k in axes:
    g=max(groups,key=lambda g:o['axes'][g,k]['value'])
    row=[k]
    for group in ('pooled',g):
        r=o['axes'][group,k]
        margin=100*(1-r['value']/r['limit'])
        assert 15<=margin<=24
        if group==g: row.append(g)
        row.extend([f"{r['value']:.9f}",str(r['limit']),f'{margin:.3f}%'])
    lines.append('| '+' | '.join(row)+' |')
for n in ['oracle1',*controls[2:]]:
    d=data[n]
    assert d['counts']['total']==117 and all(r['pass'] for r in d['cases'] if 'value' not in r)
    lines.extend(['',f'## {n}','','| Regime | Pulse | Increment | Contrast | Response | Rate | Change | Failed axes |','|---|---:|---:|---:|---:|---:|---:|---|'])
    for g in groups+['pooled']:
        lines.append('| '+' | '.join([g]+[f"{d['axes'][g,k]['value']:.8f}" for k in axes]+[', '.join(misses(d,g)) or 'none'])+' |')
lines.append('''
## Reproduction

Build the environment with the image tag used in gate.sh. Run parity.sh and then gate.sh oracle1 oracle2 nop standalone_bypass decoupled_or_static strong_competent_baseline. Run handoff.py and repair_report.py with Python 3.12. The frozen verifier and contract are preserved privately as frozen-verify.py and frozen-contract.md. The original B hashes remain in b-final.sha256. The final files are listed in repair.sha256. Each results directory holds results.json, reward.txt and output.log. B-REPORT.md and B-STATUS.json describe the earlier independent review. Fresh independent review remains pending.''')
(a/'A-REPORT.md').write_text('\n'.join(lines)+'\n')
status=json.loads((a/'A-STATUS.json').read_text())
status.update(status='ready_for_b',strong_baseline_failed_regimes=len(bad),wrong_controls_failed=len(controls))
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
