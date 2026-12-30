import json, re
from pathlib import Path
root=Path(__file__).resolve().parent
names='oracle1 oracle2 nop standalone_bypass decoupled_or_static strong_competent_baseline strong multiscale joint_smooth no_prior independent_strong'.split()
axes=['Waveform + optical','Slope + event','Spectrum','Timing ms','Registration ms','Rebound']
def load(name):
    s=(root/'checks'/f'{name}.log').read_text()
    reward,body=s.split('reward=')[1].split('\n',1)
    result=json.JSONDecoder().raw_decode(body)[0]
    assert float(reward)==int(name.startswith('oracle'))
    c=result['cases']
    m=[i for i in c if 'mean' in i]
    if name not in names[2:4]:
        assert len(m)==13 and len(c)==75 and all(i['pass'] for i in c[:2])
    flags=[[x>y for x,y in zip(i['mean'],i['limits'])] for i in m]
    return c,m,flags,reward,float(re.search(r'real\s+0m([.0-9]+)s',s)[1]),int(s.split('peak_bytes=')[1])
runs={name:load(name) for name in names}
c,m,_,_,_,_=runs['oracle1']
assert c[1:]==runs['oracle2'][0][1:]
peak=max(runs[n][5] for n in names[:2])
time=max(runs[n][4] for n in names[:2])
lines=['''# Role A repair verification

The former 75/75 controls exposed weak discrimination. Independent decoder residuals masked sensor errors. The revised waveform and slope scores combine decoder RMS with six times calibrated sensor RMS in quadrature. Timing and registration now have independent sub-frame budgets. The contract gives exact formulas and limits.

The 12 acquisition families retain the previous 60 seeds, originally screened for compatibility with the frozen decoder. No records were removed based on solver output. Each now has five bilateral interruptions near beat landmarks, five additional nominal samples per interruption and 25 local disturbances per camera with increased amplitude variance. Quantization, varying spatial gain, burst overlap, independent recovery and offset interpolation interact with the missing pulse morphology. This is synthetic engineering validation only.

## Critical path

The two required methods are checked against the starter and invoked in sequence by the isolated worker. The reference uses robust spatial consensus with temporal evidence, then profiles a regularized pulse estimate against clock changes and updates a record-specific beat template. The independent parent runs the upstream dataset and generator from the image on every prediction. Both 320-sample branches feed channel gating, attention and three paired skip connections. All six metrics use this output or its calibrated inputs. See PROVENANCE.md for the source crosswalk. No patient data or training at evaluation time.

## ARM64 Docker

The authorized imaging base runs inference on CPU. No GPU reservation or VRAM is needed. check.sh uses disposable offline containers with two CPUs and a 2800 MiB cgroup limit. The solved smoke fixture passed. Both runs agreed exactly on all metrics, integrity values and replay. Logs are checks/<name>.log. The build log is checks/repair-build.log.
''',f'Slower verification {time:.3f} s gives {600/time:.1f}× timeout coverage. Peak container memory across oracle runs was {peak:,} bytes.','''
## Oracle margins

Headroom is 100 × (limit − measured) / limit. Regime values are the largest of the twelve means for each axis. Integrity uses single-record maxima.

| Axis | Pooled | Limit | Margin | Worst regime or record | Limit | Margin |
|---|---:|---:|---:|---:|---:|---:|''']
for i,label in enumerate(axes):
    p=m[-1]['mean'][i]; q=max(row['mean'][i] for row in m[:-1])
    a=m[-1]['limits'][i]; b=m[0]['limits'][i]
    assert all(.15<=v<=.24 for v in (1-p/a,1-q/b))
    lines.append(f'| {label} | {p:.8f} | {a} | {1-p/a:.2%} | {q:.8f} | {b} | {1-q/b:.2%} |')
for i,(label,b) in enumerate(zip(['Amplitude','Slew','Count discrepancy'],[3.10,.71,1])):
    v=max(row['integrity'][i] for row in c if 'integrity' in row)
    lines.append(f'| {label} | — | — | — | {v:.8f} | {b} | {1-v/b:.2%} |')
lines.append('''
Execution, finite shape and range checks and exact replay are binary. Count discrepancy is discrete. Offset endpoints ±5 are valid physical inputs and outputs.

## Mechanical gate

Regime counts exclude separate record integrity checks. Double failures count regimes over at least two axis limits. Unimplemented integrations fail before scoring.

| Run | Reward | Passed | Failed | Failed regimes | Double failures | Pooled failed axes | Seconds |
|---|---:|---:|---:|---:|---:|---|---:|''')
counts={}
for name,(c,m,f,r,t,mem) in runs.items():
    k=sum(x['pass'] for x in c)
    counts[name]=sum(any(row) for row in f[:-1])
    double=sum(sum(row)>=2 for row in f[:-1])
    if name in ['strong','multiscale','strong_competent_baseline']:
        assert double>=4 and sum(f[-1])>=2
    failed=', '.join(axes[i] for i,v in enumerate(f[-1]) if v) or 'none' if f else '—'
    lines.append(f'| {name} | {r} | {k} | {len(c)-k} | {counts[name] if f else "—"} | {double if f else "—"} | {failed} | {t} |')
lines.append('''
The standalone control supplies an independent reconstruction CLI without implementing either method. The static control omits dynamic registration. The competent control combines robust spatial regression, bounded derivative alignment and a joint exposure-aware sparse inverse. The strong and multiscale estimators match the independent archived source files byte for byte. The joint smoother estimates offsets and waveform together. The no_prior ablation retains the reference spatial and clock estimation but omits beat recurrence.

## Control pooled errors

| Run | Waveform | Slope | Spectrum | Timing ms | Registration ms | Rebound |
|---|---:|---:|---:|---:|---:|---:|''')
for name,(_,m,*_) in runs.items():
    if m: lines.append('| '+name+' | '+' | '.join(f'{v:.8f}' for v in m[-1]['mean'])+' |')
(root/'A-REPORT.md').write_text('\n'.join(lines)+'\n')
status=root/'A-STATUS.json'
data=json.loads(status.read_text())
data.update(status='ready_for_b',wrong_controls_failed=len(names)-2,strong_baseline_failed_regimes=counts['strong_competent_baseline'],archived_strong_failed_regimes=counts['strong'],multiscale_failed_regimes=counts['multiscale'])
status.write_text(json.dumps(data,indent=2)+'\n')
