from pathlib import Path
import json
from datetime import datetime
b=Path(__file__).resolve().parent
a=b.parent
jobs=a.parents[1]/'synth/b-verify-jobs'
def read(d):
    return json.loads((d/'results.json').read_text()),float((d/'reward.txt').read_text())
lines=[]
add=lines.append
add("""# Independent pulse recovery verification

**needs_a_repair** — Both classical estimators passed all 75 checks, including all 78 error comparisons. The prior winner still earns full reward. Three of five controls were rejected.

## Scope and freeze

All ten public hashes match the handoff. Public source and binary inspection found no provenance or local identifiers. The authorized imaging image inherits root and the contract requires CPU with zero GPUs. The upstream generator uses paired encoders, channel excitation, self-attention and three skip stages. The grader runs the frozen network on fresh outputs from both required hooks. The public measurement and scoring definitions were sufficient to implement the checks.

I moved earlier tests and controls aside unread. The independent verifier was complete and hashed in b-controls/frozen.sha256 before solution inspection. I used the public decoder on clean synthetic traces to select five seeds per regime from 260 proposals, favoring low clean errors and safe peaks. The selection script is b-controls/screen.py. This favors decoder-compatible morphology and may reduce difficulty. No hidden cases or thresholds were changed after baseline results.

## Workloads and scoring

The 12 equal groups cover rest, slow and rapid pulses, respiratory modulation, alternans, wrist motion, facial noise, clock reversal at the offset boundary, interrupted upstrokes, missing rebounds, sustained drift and combined stress. Nominal periods span 40–61 samples. Each record includes quantization, spatial interference, heteroscedastic noise, correlated local bursts and three shared interruptions with varying recovery. The 60 integrity checks cover amplitude, slew and peak counts. Each group and the pooled set must pass all six errors. Execution and exact replay complete the 75 cases. Early failures report only attempted checks.

A separate unprivileged worker receives only measurement arrays. The parent checks source operations and frozen hashes, validates binary replies and scores the independent decoder. Invalid shapes, complex or nonfinite results, excess offsets, crashes and timeouts fail closed. The contract defines only valid sensor inputs. Memory enforcement samples aggregate worker UID RSS every 25 ms, so brief spikes may escape and shared pages may be counted twice. This is process separation within the shared container, with no guarantee against privileged image modifications.

## Native Harbor 0.28.0

| Agent | Reward | Passed | Failed | Verify s | Exceptions |
|---|---:|---:|---:|---:|---:|""")
for name in ['oracle','nop']:
    d=next((jobs/(a.name+'-'+name)).glob('*/result.json')).parent
    trial=json.loads((d/'result.json').read_text())
    assert trial['exception_info'] is None
    v=trial['verifier']
    seconds=(datetime.fromisoformat(v['finished_at'])-datetime.fromisoformat(v['started_at'])).total_seconds()
    j,r=read(d/'verifier')
    c=j['counts']
    add(f"| {name} | {r} | {c['pass']} | {c['fail']} | {seconds:.6f} | 0 |")
    if name=='oracle':
        oracle=j
        ratio=600/seconds
add(f"""
The 600 s timeout is {ratio:.2f} times oracle verification. The worker peaked at {oracle['cases'][0]['peak_kib']} KiB sampled RSS. Harbor logged a host-side model cost lookup fallback. The verifier uses no network services.

## Private controls

| Control | Reward | Passed | Failed | Regimes failing |
|---|---:|---:|---:|---:|""")
models=[oracle]
for name in ['nop','standalone-bypass','static','strong','multiscale']:
    j,r=read(b/name)
    c=j['counts']
    fails=sum(not x['pass'] for x in j['cases'] if 'mean' in x and x['name']!='pooled') if c['total']==75 else '—'
    add(f"| {name} | {r} | {c['pass']} | {c['fail']} | {fails} |")
    if name in ('strong','multiscale'):models.append(j)
add("""
The private scripts reuse the independent prior B controls. Nop and the standalone prediction module leave the hooks missing. Static uses weighted demixing, interpolation and zero delay. Strong uses robust spatial reweighting, bounded registration from integrated differences and sparse joint recovery with a third-difference penalty. Multiscale is the archived winner and uses several registration spans. Both avoid beat templates. Run b-controls/run.sh and b-controls/harbor.sh with Bash from the repository root.

## Error comparisons

Margins equal 100 × (1 − oracle error / limit). Worst means the largest of the twelve five-record means for each estimator independently.

| Scope | Axis | Oracle | Strong | Multiscale | Limit | Oracle margin |
|---|---|---:|---:|---:|---:|---:|""")
for key,scope,labels,limits in [
('mean','Pooled',['Waveform','Slope','Spectrum','Timing ms','Registration ms','Rebound'],oracle['cases'][-1]['limits']),
('mean','Worst group',['Waveform','Slope','Spectrum','Timing ms','Registration ms','Rebound'],oracle['cases'][-2]['limits']),
('integrity','Worst record',['Amplitude','Slew','Peak count difference'],[3.10,.76,1])]:
    for i,(label,limit) in enumerate(zip(labels,limits)):
        vals=[max(c[key][i] for c in j['cases'] if key in c and (c['name']=='pooled')==(scope=='Pooled')) for j in models]
        add(f"| {scope} | {label} | "+' | '.join(map(str,vals))+f" | {limit} | {(1-vals[0]/limit)*100:.2f}% |")
add("""
## Repair finding

The public model leaves burst duration, joint dropout severity and channel coherence largely unspecified. The selected realizations permit robust smoothing to pass every regime. This result applies to this independently frozen suite. Role A reported different outcomes on its own acquisition distribution. For the next round, specify quantitative stress ranges for sustained pulse-aligned corruption and simultaneous outages, then verify discrimination and clean-decoder feasibility together before release. Tightening the pooled slope limit alone leaves little room to retain 15% oracle headroom.""")
(a/'B-REPORT.md').write_text('\n'.join(lines)+'\n')
defect='Strong baseline and archived multiscale winner each passed 75/75 (reward 1.0, zero failing regimes). Pooled axes [waveform, slope, spectrum, timing ms, registration ms, rebound]. '
for name,j in zip(['oracle','strong','multiscale'],models):
    defect+=name+' '+str(j['cases'][-1]['mean'])+'. '
defect+='Limits '+str(oracle['cases'][-1]['limits'])+'.'
(a/'B-STATUS.json').write_text(json.dumps(dict(status='needs_a_repair',defects=[defect]),indent=2)+'\n')
