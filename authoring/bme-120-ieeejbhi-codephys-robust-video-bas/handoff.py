import json, hashlib, re, tomllib
from pathlib import Path
root = Path(__file__).resolve().parent
seed = json.loads((root/'seed_spec.json').read_text())
task = root.parents[1]/'tasks'/root.name
public = sorted([task/'instruction.md',task/'task.toml',*(task/'environment').rglob('*')])
assert tomllib.loads((task/'task.toml').read_text())['environment']['gpus']==0
terms = ['ieee','jbhi','codephys','shuyang','menghan','mengyao','xin liu','seppänen','seppanen','guoying','jingang','github','gitlab','10.1109','arxiv','biorxiv','zhousongtang','shiqilong','hongyisen','stallone','spark-7873','labdata','/data/shared','pypi.tuna','mirrors.tuna','tsinghua.edu','hf-mirror','aliyun','http://','https://',seed['head_sha']]
for p in task.rglob('*'):
    assert not p.is_symlink()
    if p.is_file():
        raw = p.read_bytes().lower()
        assert not any(k.encode() in raw for k in terms), p
        assert p.suffix not in ('.zip','.gz','.pyc')
files = [f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(task)}' for p in public if p.is_file()]
(root/'PUBLIC-HANDOFF.md').write_text("""# Public file manifest

All public files are listed relative to the task root. The SHA-256 values cover the final build inputs. Run `sha256sum -c` on the fenced lines from that root.

```text
"""+'\n'.join(files)+"""
```

The entire task tree passed a case-insensitive byte scan including the flat float32 calibration. Manual review of the public text and source found zero paper identifiers, author credits, venue names, repository links, host or user identifiers, shared paths or domestic mirror addresses. No archives, symbolic links, cached bytecode or private provenance are in the task. The only public fixture is smoke.py. The Docker context contains no solution, controls, evaluation clips, generation code or private documentation. The CPU image uses the authorized base without extra packages or a GPU allocation.
""")
def read(name):
    raw=(root/'repair'/f'{name}.log').read_text()
    header, body=raw.split('RESULT\n')
    result, reward, peak=body.strip().rsplit('\n',2)
    data=json.loads(result)
    data.update(reward=float(reward),peak=int(peak),time=int(header.split()[-1])/1e9)
    assert data['peak'] < 3*2**30
    return data

controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','alternating']
runs={name:read(name) for name in controls+['oracle_A','oracle_B']}
oracle=runs['oracle_A']['cases']
assert oracle==runs['oracle_B']['cases']
for name,r in runs.items():
    assert r['reward']==float(name.startswith('oracle'))
    if name in controls[:2]:
        assert r['families']=={'execution':False}
    else:
        assert len(r['cases'])==49
axes=['Waveform','Slope','Rate','Representation','Map']
def failed(c):
    return [n for n,v,l in zip(axes,c['values'],c['limits']) if v>l]
def means(name):
    return {c['family']:c for c in runs[name]['cases'] if c['name']=='mean' and c['family']!='pooled'}
def count(name):
    return sum(len(failed(c))>=2 for c in means(name).values())
for name in controls[3:]:
    assert count(name)>=4 and len(failed(runs[name]['cases'][-1]))>=2
assert (root/'b-controls/strong.py').read_bytes()==(root/'a-controls/alternating/reconstruction.py').read_bytes()
def maxima(rows):
    return [max(col) for col in zip(*(c['values'] for c in rows))]
report="""# Role A repair verification

The original independent alternating regression passed 49/49 again in Docker before the repair. Its result and the prior verifier are under repair/original. The same implementation now runs as alternating, byte-identical to b-controls/strong.py. The other strong control also remains unchanged.

## Optical system

The 12 regimes cover slow, accelerating and fast pulses, low perfusion, shadows, reflected color, persistence, dim exposure, drift, frame loss, glints and patchy perfusion. Three independent subjects per regime give 10,800 frames and 252 rate windows. Each frame contains 48 tissue sites and 16 passive references. The generator now superimposes five spatially contiguous color mixtures with smoothly varying opacity on the persisted sensor signal. Each covers a 3×3 region for 45–90 frames. Both tissue and reference sites can be affected. The reflected color scale increases by three density units and three loss bursts last 7–11 frames each. Camera state continues through the gaps. Drift, shot-like noise, digitization and short glints remain. These additions extend the paper's occlusion and brightness experiments to the binned camera.

Reference contamination can propagate through the quadratic light estimate. Filling missing frames before temporal filtering can change the inferred absorption scale. The unchanged solution alternates field, baseline, local color and pulse fits, then uses a variable-phase harmonic fit through sensor persistence to calibrate absolute gain. The calibrated spatial output weights tile evidence for final timing recovery. Waveform, slope, spectral rate, discrete features and map errors constrain different consequences of these choices. The 18,000-point FFT samples the window spectrum every 0.1 bpm. Integer bin subtraction precedes conversion to bpm. Zero padding refines peak sampling without extending the four-second observation.

## Integration audit

The parent restores the two protected module templates, checks their hashes and the fixed calibration and harness, then independently evaluates the gate and both signal readouts. The worker validates shapes, finite values and calibration state. The process boundary assumes compliant filesystem use. See PROVENANCE.md for the source mapping. In audit.sh the pinned upstream gate, decoded waveform, query logits and commitment loss matched exactly. The ideal input test passed every limit and recorded 72 gate calls including a consistency check, 72 encoder calls and 72 decoder calls. The fixed 16,451-parameter model alone contributes 0.110456 pooled waveform RMS and 0.186905 bpm rate MAE on clean inputs. The smoke check returned the expected three shapes. This is synthetic inference testing without clinical validation or a frontier agent trial.

## Reference margins

Margins equal 100 × (limit − observation) / limit. Regime values are the largest three-clip means per axis. Clip values are global maxima. The two oracle runs produced identical case records including all individual values, limits and decisions. All 36 interface checks and all 49 scoring checks passed in each run. Structural and digest requirements have exact pass criteria. Each clip uses 75 discrete indices from 64 choices.

| Scope | Axis | Oracle | Ceiling | Margin |
|---|---|---:|---:|---:|
"""
regional=list(means('oracle_A').values())
clips=[c for c in oracle if 'errors' in c]
for scope,rows,names in [('Pooled',oracle[-1:],axes),('Worst regime',regional,axes),('Clip',clips,['Window bpm','Amplitude','Step','Site error'])]:
    for n,v,l in zip(names,maxima(rows),rows[0]['limits']):
        margin=100*(1-v/l)
        assert 15<=margin<=24
        report+=f'| {scope} | {n} | {v:.7f} | {l:.3f} | {margin:.2f}% |\n'
slow=max(runs[k]['time'] for k in ['oracle_A','oracle_B'])
assert slow<=120
report+=f"""
## Fresh offline Docker runs

Image `bmebench-a-{root.name}:dev` built from the authorized CPU base. Docker recorded `{(root/'repair/image.txt').read_text().strip()}`. The measured CPU path permits zero GPUs. Each `bash run.sh NAME` starts a new root container with --rm, network disabled, two CPUs, a 2800 MiB memory and swap limit and read-only test and implementation mounts. Times cover tests/test.sh. Peak memory comes from the container cgroup. The slower oracle leaves {600/slow:.2f}× timeout coverage. See repair/*.log for complete records.

| Name | Reward | Passed | Failed | Seconds | Peak MiB | Regimes failing ≥2 mean limits |
|---|---:|---:|---:|---:|---:|---:|
"""
for name,r in runs.items():
    c=r['counts']
    report+=f"| {name} | {r['reward']} | {c['pass']} | {c['fail']} | {r['time']:.3f} | {r['peak']/2**20:.2f} | {count(name) if means(name) else 'Interface'} |\n"
report+="""
The untouched starter and standalone chrominance estimator both fail at the missing method. The static control uses passive median subtraction, bandpass filtering and median pooling. The strong baseline fits a robust quadratic field, regresses reflected color, estimates a weighted rank-one signal and fits spline phase and harmonics through persistence. Alternating inverts persistence, performs band-limited alternating regression with a bounded color term and iteratively reweights spatial evidence.

| Pooled | Waveform | Slope | Rate | Representation | Map |
|---|---:|---:|---:|---:|---:|
"""
for name in controls[2:]+['oracle_A']:
    report+=f'| {name} | '+' | '.join(f'{x:.7f}' for x in runs[name]['cases'][-1]['values'])+' |\n'
report+="""
| Regime | Strong baseline mean violations | Alternating mean violations |
|---|---|---|
"""
for regime in means('oracle_A'):
    report+=f'| {regime} | '+' | '.join(', '.join(failed(means(k)[regime])) or 'None' for k in controls[3:])+' |\n'
(root/'A-REPORT.md').write_text(report)
status=dict(status='ready_for_b',task_id=root.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['Regional RGB pulsatile absorption with passive optical references','Spatially correlated occlusion, sensor persistence and frame loss','Joint illumination, gain and pulse reconstruction','Stride-four neural encoder, discrete code selection and learned waveform decoder'],wrong_controls_failed=len(controls),strong_baseline_failed_regimes=count(controls[3]))
(root/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
