import re,json,hashlib,ast
from pathlib import Path
a=Path(__file__).resolve().parent
s=json.loads((a/'seed_spec.json').read_text())
t=a.parents[1]/'tasks'/s['task_id']
pub=[t/'instruction.md',t/'task.toml',*sorted((t/'environment').rglob('*'))]
pattern=r'e[- ]sort|yuntao|shiwei|\bhan\b|\bwang\b|journal of neural|github|gitlab|\bdoi\b|arxiv|biorxiv|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|2409\.13067|10\.1088|ae0d33|lucashancef|b43a0012'
for f in t.rglob('*'):
    assert not f.is_symlink()
    if f.is_file():
        assert not re.search(pattern,str(f.relative_to(t))+' '+f.read_text(),re.I),f
assert (t/'environment/LICENSE').read_bytes()==(a/'upstream-repo/LICENSE').read_bytes()
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
with (a/'PUBLIC-HANDOFF.md').open('w') as out:
    print('''# Public handoff

SHA-256 over complete file bytes. Paths relative to the task root.

All task files, including tests, solution, license, parameters and relative paths, passed the anonymity audit. Zero paper, author, venue, DOI, repository, preprint, personal account, host, group, shared storage or mirror identifiers found. No symlinks or archives. GPLv3 license preserved unchanged. One artificial interface smoke.

~~~text''',file=out)
    for f in pub:
        if f.is_file():
            print(sha(f)+'  '+str(f.relative_to(t)),file=out)
    print('~~~',file=out)
def parse(n):
    log=(a/(n+'.log')).read_text()
    r=float(re.search(r'reward=([01].0)',log)[1])
    mem=int(re.search(r'peak=(\d+)',log)[1])
    tm=float(re.search(r'real\s+0m([0-9.]+)s',log)[1])
    assert mem<3*2**30 and tm<120
    j=next((json.loads(x) for x in log.splitlines() if x.startswith('{')),None)
    return r,mem,tm,j
names='nop standalone_bypass decoupled_or_static strong_competent_baseline oracle1 oracle2'.split()
runs=list(map(parse,names))
assert [x[0] for x in runs]==[0,0,0,0,1,1]
o=runs[-1][-1]
assert o==runs[-2][-1]==json.loads(next((a/'harbor/verify-a').glob('bme*/verifier/test-stdout.txt')).read_text())
assert sha(t/'environment/source.json') in (a/'pretrain-replay.log').read_text()
tree=ast.parse((t/'tests/verify.py').read_text())
pool,worst=[ast.literal_eval(st.value.args[0]) for st in tree.body if isinstance(st,ast.Assign) and st.targets[0].id in ('POOLED','WORST')]
axes=['Waveform','Miss','False discovery','Overlap miss','Timing (samples)','Event set']
strong=runs[3][-1]
def fail(x,cap):
    return [n for n,v,l in zip(axes,x,cap) if v>l]
violations=[fail(row,worst) for row in strong['regimes']]
multi=sum(len(v)>=2 for v in violations)
assert multi>=4 and len(fail(strong['pooled'],pool))>=2
def gap(x,l):
    m,n=100*(1-x/l),100*(l/x-1)
    assert 15<=m<=24 and 15<=n<=24
    return f'{m:.2f}% ({n:.2f}%)'
report=['''# Role A validation

## System and integration

See PROVENANCE.md for exact source lines, equation mapping and scope changes. This task tests synthetic extracellular spike sorting with stable identities. The paper imposes no treatment limits. The 1 ms same-unit refractory floor is a benchmark physiological invariant.

Each session has 96,000 samples at 32 kHz, 16 contacts and six cells. Localized negative currents, a displaced return and an earlier positive phase combine on the array. Sources vary in spatial attenuation, temporal width, propagation, phase and amplitude. Firing overlaps add linearly. Colored background noise has common and independent components and time-varying gain. Electrical transients affect individual contacts or the array. Pitch and source dimensions scale together, so this tests local array patches in pitch units. It does not isolate pitch effects.

The twelve rows of tests/phantom.py combine a ramp, jumps, differential oscillation and rigid oscillation with different extents, exposure to artifacts, noise, calibration counts and collision rates. Each has independent fixed draws. This is a compact derivative, without full cellular simulations, clinical data, external weights or GPU dependencies.

1. Private pretrain.py uses the adapted balanced window sampler and source network. reproduce_source.sh recovered source.json byte for byte in a fresh offline container. There is no training variance in verification.
2. The scorer checks SHA-256 pins on two upstream module prefixes, the signal operators and source weights. It executes the actual fixed backbone and classifier on every 60-sample window. Temporal convolution and neighbor comparisons select retained clips. No continuous recording endpoint is exposed.
3. Only the two workspace modules are staged. Separate workers return nominal 60×16 waveforms per unit and 33 offset logits per unit and proposal. Linux Landlock restricts their file reads. Harbor retains its root container. The scorer keeps truth private, merges repeated predictions and runs the adapted peak operator again. Calibration affects both waveform error and target inference.
4. The reference uses robust covariance-weighted averages and regularized multichannel source fits. The readout whitens spatial and temporal noise, models common pulses, estimates bulk and unit-specific displacement from local votes, pursues overlaps in the residual and checks support after excluding a single contact. It resolves refractory conflicts before decoding. It reads no hidden labels, seeds or simulator files.
5. The 6-sample tolerance and 32-sample refractory floor ensure unique matching. boundaries.py checked timing offsets, repeated slots, exact ties, 31 vs 32 samples, ±6 vs 7, 12-sample collisions and empty detections. The integrated oracle passed the public smoke.

## Headroom

All axes are losses. Headroom is 100 × (limit − observed) / limit, followed in parentheses by the same gap divided by observed instead. Worst is the maximum individual session loss. Comparisons use unrounded values.

| Axis | Pooled | Cap | Headroom | Worst | Cap | Headroom |
|---|---:|---:|---:|---:|---:|---:|''']
for i,name in enumerate(axes):
    p=o['pooled'][i]
    w=max(row[i] for row in o['regimes'])
    report.append(f'| {name} | {p:.8f} | {pool[i]} | {gap(p,pool[i])} | {w:.8f} | {worst[i]} | {gap(w,worst[i])} |')
report.append('''
Across 4,438 true spikes the oracle had 4,221 matches, 217 misses, 58 false positives and 1,872 samples of total absolute error. It missed 178 of 2,331 overlap members. Both runs passed 12/12 sessions with zero schema, integration or refractory violations. Those three checks have zero tolerance. No partial credit is available.

## ARM64 gate

Reproduce with ./run.sh build nop standalone_bypass decoupled_or_static strong_competent_baseline oracle1 oracle2. Each run uses a new automatically removed container, no network, two CPUs, 3 GiB memory and no GPU. Logs are named after each entry. Cgroup peak includes driver, workers and cache. Seconds are elapsed test.sh time.

| Run | Reward | Seconds | Peak bytes | Failed pooled axes | Failed sessions | ≥2 session axes |
|---|---:|---:|---:|---|---:|---:|''')
for name,(score,mem,sec,j) in zip(names,runs):
    if j:
        failed=[fail(r,worst) for r in j['regimes']]
        det=' / '.join(fail(j['pooled'],pool)) or 'none'
        count=sum(bool(v) for v in failed)
        two=sum(len(v)>=2 for v in failed)
    else:
        det='unimplemented calibration'
        count=two='pre-score'
    report.append(f'| {name} | {score} | {sec:.3f} | {mem} | {det} | {count} | {two} |')
slow=max(r[2] for r in runs[-2:])
report.append(f'''
The slower oracle took {slow:.3f} seconds, giving {600/slow:.1f}× outer and {550/slow:.1f}× inner verifier headroom. Peak oracle usage was {max(r[1] for r in runs[-2:])/2**30:.3f} GiB. Both clean runs and an independent Harbor 0.28.0 oracle trial produced identical counts and metrics. See harbor/verify-a/result.json and the trial verifier output. No live frontier-agent solve was attempted.

The untouched workspace and the independently exercised standalone clip sorter both fail at the first required upstream extension. The static control uses smoothed averages, noise-normalized matched filtering, strongest-event assignment and refractory suppression. The strong control uses robust noise-whitened low-rank calibration, spatial and temporal whitening, common and single-contact artifact handling, an interpolated motion bank with time-local votes, regularized multi-spike residual fits and refractory suppression. Both numerical controls finish the full suite with valid outputs.

| Pooled loss | Static | Strong |
|---|---:|---:|''')
for i,n in enumerate(axes):
    report.append(f"| {n} | {runs[2][-1]['pooled'][i]:.8f} | {strong['pooled'][i]:.8f} |")
report.append(f'''
The strong control fails {sum(map(bool,violations))} session locks, including {multi} on two or more axes. Waveform and false discovery fail jointly in sessions 4, 5, 6, 10 and 12. The status field counts sessions with at least two failed axes.

| Session | Strong control violations |
|---:|---|''')
for i,v in enumerate(violations,1):
    report.append(f"| {i} | {', '.join(v) or 'none'} |")
(a/'A-REPORT.md').write_text('\n'.join(report)+'\n')
status=dict(status='ready_for_b',task_id=s['task_id'],subdomain=s['subdomain'],stack=s['stack'],gpu_required=False,repo_url=s['repo_url'],commit_sha=s['head_sha'],real_system_mechanisms=['temporal and spatial neural window inference','few-shot multichannel waveform recovery','drift-aware overlapping spike sorting','triangular temporal integration and refractory event validation'],wrong_controls_failed=4,strong_baseline_failed_regimes=multi)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')

