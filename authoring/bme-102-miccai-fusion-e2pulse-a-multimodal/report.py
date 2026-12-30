from pathlib import Path
import json,re
root=Path(__file__).resolve().parent
def read(name):
    log=(root/'checks'/f'{name}.log').read_text()
    r=json.loads(next(s for s in log.splitlines() if s.startswith('{"counts"')))
    if name!='workload_only':
        r.update(time=float(re.search(r'real\s+0m([.0-9]+)s',log)[1]),
                 peak=int(re.search('peak_bytes=(.*)',log)[1]),reward=re.search('reward=(.*)',log)[1])
    return r
def errors(r,g):
    return {c['name']:c for c in r['cases'] if 'limit' in c and c['family']==g}
def failed(r,g):
    return [n for n,c in errors(r,g).items() if not c['pass']]
runs='oracle1 oracle2 nop standalone_bypass decoupled_or_static strong_competent_baseline multiscale strong independent_strong joint_smooth'.split()
results={n:read(n) for n in runs}
a,b=list(results.values())[:2]
assert a['cases'][3:]==b['cases'][3:] and a['counts']['pass']==142
groups=list(a['families'])[1:-1]
axes=list(errors(a,'pooled'))
assert len(groups)==12 and len(axes)==6
for n in ['strong','multiscale']:
    assert (root/f'b-controls/{n}.py').read_bytes()==(root/f'a-controls/{n}/recovery.py').read_bytes()
old=read('workload_only')
lines=[]
put=lines.append
put(f"""# Role A repair verification

The independent multiscale and single-scale estimators previously passed 142 and 141 checks respectively. Both source files match the B controls byte for byte. With the broader acquisitions alone, multiscale fails {old['counts']['fail']} of the original 142 checks under the original formulas and limits (checks/workload_only.log). The old narrow workload is archived in repair-input/tests.

## Coupled acquisition and inference

The suite restores the broader physiological generator from the earlier A workload with the current B worker and independent decoder. Twelve regimes have five 16-second records each. Nominal periods span 36–62 samples. Beat spacing, width, notch position, rebound and amplitude vary. Wrist polarity and exposure-smoothed facial signals carry common and spatial motion, heteroscedastic noise and overlapping local bursts. Displacements project onto calibrated sensitivities across nearby channels. Shared interruptions recur with unequal recovery times. Separate fixed streams control physiology, acquisition, coherent slips and transport. All records count equally.

Window normalization could hide a scale or offset error. Waveform and slope now include the absolute calibration error of the synchronous optical and differential traces respectively, in quadrature with the original decoded errors. The four remaining metrics and all integrity limits are unchanged. No test selects cases by solver performance.

The unchanged reference compares spatial consensus sets and estimates persistent corruption. A sparse solve combines differences and optical integration with clock refinement and a within-record beat template. The worker runs the two required hooks in the upstream dataset and generator. The parent verifies frozen method trees and decoder hashes, then runs upstream window normalization, paired encoders, channel excitation, residual attention, projection and three paired skip stages. The weights are a fixed synthetic calibration. See PROVENANCE.md for scope.

The ablation runs the actual graph and interface smoke on CPU. The following values are decoded waveform RMS alone, before adding optical error.

```
{(root/'checks/ablation.log').read_text().strip()}
```

Either missing branch exceeds the full waveform budget even before adding optical error. The final value quantifies the output change from disabling attention. The standalone estimator also produced finite pulse and offset vectors directly (checks/bypass_cli.log). It leaves both hooks unimplemented.

## Docker verification

Build environment/ as bmebench-a-{root.name}:dev. From this directory run `bash check.sh {' '.join(runs)}` and `bash ablate.sh`. Each run uses a fresh auto-removed offline ARM64 container, two cores and a 2800 MiB cgroup. CPU inference uses no GPU slot. The memory column gives cgroup peak bytes. Worker RSS monitoring alone does not bound all descendant memory. The worker runs unprivileged under the documented access restrictions.

| Run | Passed | Failed | Reward | Regimes failing metrics | Regimes failing ≥2 axes | Seconds | Peak bytes |
|---|---:|---:|---:|---:|---:|---:|---:|""")
for i,(n,r) in enumerate(results.items()):
    c=r['counts']
    assert r['reward']==('1.0' if i<2 else '0.0')
    assert r['peak']<3*2**30 and r['time']<=120
    k=sum(bool(failed(r,g)) for g in groups)
    m=sum(len(failed(r,g))>=2 for g in groups)
    if i>=5: assert m>=4,(n,m)
    if not errors(r,'pooled'): k=m='—'
    put(f"| {n} | {c['pass']} | {c['fail']} | {r['reward']} | {k} | {m} | {r['time']} | {r['peak']} |")
put(f"""
The 600 s timeout is {600/max(a['time'],b['time']):.1f} times the slower oracle. Exact replay, 60 integrity results, individual errors and 78 aggregate checks match between runs. Missing hooks stop the worker before numerical scoring.

The static control averages bandpassed estimates without delay correction. The designated strong baseline uses robust Huber and Tukey weights, bounded Powell registration and regularized differential and optical inversion. The B controls use robust spatial fits, bounded registration and iteratively reweighted inversion. Multiscale combines several increment spans and a second robust registration fit. Independent_strong uses three spans. Joint_smooth jointly estimates clock and waveform without beat templates.

## Oracle headroom

Margins are 100 × (1 − error / limit) computed before rounding. The worst regime is the largest five-record mean. Timing and registration use ms.

| Axis | Pooled | Limit | Margin | Worst regime | Mean | Limit | Margin |
|---|---:|---:|---:|---|---:|---:|---:|""")
for axis in axes:
    g=max(groups,key=lambda g:errors(a,g)[axis]['value'])
    def row(g):
        c=errors(a,g)[axis]
        margin=100*(1-c['value']/c['limit'])
        assert 15<=margin<=24
        return f"{c['value']:.8f} | {c['limit']} | {margin:.2f}%"
    put(f'| {axis} | {row("pooled")} | {g} | {row(g)} |')
put('\n| Record integrity | Maximum | Limit | Margin |\n|---|---:|---:|---:|')
for i,(key,limit) in enumerate(zip(['Absolute pulse','Absolute step','Peak count discrepancy'],[3.10,.76,1])):
    v=max(c['integrity'][i] for c in a['cases'] if 'integrity' in c)
    put(f'| {key} | {v:.8f} | {limit} | {100*(1-v/limit):.2f}% |')
put('\nThe count tolerance is discrete. Frozen operations, bounded offsets, finite vectors and exact replay are mandatory.\n\n## Failed mean checks\n\n| Regime | Designated strong | Single scale | Multiscale |\n|---|---|---|---|')
for g in groups+['pooled']:
    put('| '+g+' | '+' | '.join(', '.join(failed(results[n],g)) or '—' for n in ['strong_competent_baseline','strong','multiscale'])+' |')
(root/'A-REPORT.md').write_text('\n'.join(lines)+'\n')
status=json.loads((root/'repair-input/A-STATUS.json').read_text())
status.update(wrong_controls_failed=len(runs)-2,strong_baseline_failed_regimes=sum(len(failed(results['strong_competent_baseline'],g))>=2 for g in groups))
(root/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
