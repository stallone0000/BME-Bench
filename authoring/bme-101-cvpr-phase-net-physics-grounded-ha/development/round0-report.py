from pathlib import Path
import json, hashlib, re, tomllib

root=Path(__file__).resolve().parent
seed=json.loads((root/'seed_spec.json').read_text())
task=root.parents[1]/'tasks'/root.name
public=sorted([task/'task.toml',task/'instruction.md',*(task/'environment').rglob('*')])
banned=r'phase.?net|[a-z]+://|bo zhao|dan guo|junzhe cao|yong xu|bochao zou|tao tan|yue sun|zitong yu|CVPR|arxiv|biorxiv|github|gitlab|/data/shared|zhousongtang|shiqilong|hongyisen|stallone|labdata|spark-7873|pypi.tuna|mirrors.tuna|tsinghua|hf-mirror|aliyun|\bdoi\b|2509\.24850|b0a5bfe414df|physics.grounded harmonic|conference on computer vision'
for p in task.rglob('*'):
    assert not p.is_symlink()
    if p.is_file():
        data = p.read_text()
        assert not re.search(banned,str(p.relative_to(task))+' '+data, re.I),p
        if p.suffix=='.py':
            compile(data,str(p),'exec')
meta=tomllib.loads((task/'task.toml').read_text())
assert meta['environment']['gpus']==0 and 'environment' not in meta['verifier']
assert hashlib.sha256((task/'environment/core.py').read_bytes()).hexdigest() in (task/'tests/verify.py').read_text()
hashes='\n'.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(task)) for p in public if p.is_file())
handoff="""# Public handoff

The public surface is exactly the eight regular files below. Paths are relative to the task directory. The Docker build copies only the contract and Python files into the working directory. The CPU image requires no compose override or package installs. The single smoke input exercises the interface on eight constant frames.

The file inspection and case-insensitive content scan found zero provenance or anonymity leaks. Checks covered source titles, methods identifying the release, authors, venue, identifiers, URLs, host identities, shared paths, mirror strings and hidden archive metadata. The task contains no symlinks, archives, datasets, snapshots, credentials or checkpoint files. The assigned task directory name stays outside the agent workspace. Preserve the tests and solution as private evaluation material.

## SHA-256

```text
"""+hashes+"\n```\n"
(root/'PUBLIC-HANDOFF.md').write_text(handoff)

def read(tag):
    path=root/'runs'/(tag+'.log')
    d={'family':[]}
    for line in path.read_text().splitlines():
        s=line.split()
        if not s: continue
        if s[0]=='family': d['family'].append(list(map(float,s[2:])))
        if s[0] in ['pool','worst']: d[s[0]]=list(map(float,s[1:]))
        if s[0] in ['peak','reward','memory_peak','verify_ns']: d[s[0]]=float(s[1])
    return d
ref,rep=read('oracle1'),read('oracle2')
for key in ('pool','worst','family','reward','peak'):
    assert ref[key]==rep[key]
assert ref['reward']==1 and len(ref['family'])==12
assert json.loads((root/'harbor/round0-oracle/result.json').read_text())['stats']['evals']['oracle__adhoc']['metrics'][0]['mean']==1.
names=['Regional interference','Pulse','Slope','Rate','Blackout pulse']
codes='IPSRB'
pool=[.341,.138,.071,1.12,.220]
worst=[.373,.165,.112,1.40,.294]
def fail(row,limits):
    return ''.join(c for c,x,y in zip(codes,row,limits) if x>y)
def table(row):
    return '| '+' | '.join(map(str,row))+' |\n'
def values(row):
    return ' / '.join(f'{v:.9f}' for v in row)
def percent(v,limit):
    gap=100*(1-v/limit)
    assert 15<=gap<=24 and 15<=100*(limit/v-1)<=24
    return f'{gap:.2f}%'
r="""# Round 0 engineering report

## Scope and integration

The fit gate passed. The official source implements an RGB-to-pulse network with spatial attention and gated temporal convolutions. The paper motivates local compliance, an optical observation and causal pulse dynamics. The release also has noncausal components. PROVENANCE.md identifies those differences and the exact extracted lines. This task extends two modules at the registered-region and temporal interfaces. It tests the sensing operators in a new deterministic instrumentation setting. No inference about clinical performance or reproduction of the paper's dataset results is warranted.

The 24 films represent 20,160 exposures and 1,290,240 tile measurements. Each film uses 30 Hz sampling, a 150-frame presimulation and three damped modes with a common varying cardiac clock. The generator computes driving forces with the local discrete dynamic stiffness, then integrates velocity with implicit damping and advances displacement. Log attenuation carries this response into 64 RGB regions. Exposure, wavelength-dependent changes, signed spatially variable leakage, independent sensor error, partial obstruction and full shutter losses affect the recordings. Reference intensities track the exposure setting. The clean cardiac displacement, clock and interference field stay in the parent.

The grader calls the submitted classes in separate single-frame workers with locked-down filesystem access on Linux. It checks the firmware digest before executing the extracted spatial normalization, weighted reduction, static and first-difference concatenation and causal gated residual on CPU. Missing sites have zero weight. Identical source interfaces are used in smoke and grading. The temporal worker sees four numbers per exposure and cannot call the camera worker. The two stages can only exchange their measurement through this firmware. An extra clip estimator alone never supplies the missing logit or temporal outputs.

The reference learns per-site optical nuisance transfer online, calculates a robust common pulse estimate and balances the regional weights against optical error and aggregate bias. High selectivity competes with coverage and noise. The temporal module uses the retained spectral projection for acquisition, compensates the gated readout, propagates three coupled quadratures and estimates drift, frequency and rate of change. Delayed covariance updates refine the waveform and trailing rate. Strong smoothing competes with the slope and recovery from a changing clock during outages. A common-transfer prototype was too easy for a calibrated baseline. The final heterogeneous camera and independent second drift field required revalidation of every control.

## Verification

The build used bmebench-base-neuro-signal:arm64 and produced bmebench-a-"""+root.name+""":dev. Image ID is 409056def8c813c804c36751f077cba0fd25491637e0d4585157b1ffd9fe2ba6. Use gate.sh with arguments oracle1 oracle2 nop standalone_bypass decoupled_or_static robust_chirp strong_competent_baseline after building the image. Each run gets a fresh automatically removed Docker container, no network, two CPUs and 3 GiB with no extra swap. CPU execution met the budget without a GPU. VRAM use was zero. The test host uses Linux Landlock ABI 3 or later. No held-out model-agent trial was executed.

"""
for j,d in enumerate([ref,rep],1):
    seconds=d['verify_ns']/1e9
    assert seconds<120 and d['memory_peak']<=3*2**30
    r+=f"- Run {j} scored 1.0 in {seconds:.3f} s including verifier startup, with {600/seconds:.1f}× timeout coverage and {int(d['memory_peak']):,} bytes peak cgroup memory.\n"
r+="""
The two runs matched at all printed digits for every family, pooled statistic and maximum. The additional Harbor 0.28.0 oracle trial scored 1.0 with zero exceptions (harbor/round0-oracle/result.json). check.sh verified the 24 input domains, optical noise calibration, prefix invariance at eight cut points and independent NumPy reconstruction of the fixed electronic readout. Explicit zeroing of the parametrized convolution weights avoids dependence on initialization under no-grad execution.

## Quantitative limits

Headroom is 100 × (limit − observation) / limit. Both this convention and normalization by the observation fall within 15–24% for the ten comparisons. Worst means the largest regime score on each axis. Each regime must pass all five ceilings independently.

| Error | Pooled | Limit | Margin | Worst | Limit | Margin |
|---|---:|---:|---:|---:|---:|---:|
"""
for name,x,y,l,m in zip(names,ref['pool'],ref['worst'],pool,worst):
    r+=table([name,f'{x:.9f}',l,percent(x,l),f'{y:.9f}',m,percent(y,m)])
r+="""
| Hard check | Required | Both oracle runs |
|---|---|---|
| Maximum normalized site weight | ≤ 0.16 plus 1e−10 tolerance | 0.128, 20% margin |
| Missing-site weight | 0 | 0 by construction |
| Logits | finite 8×8 within ±40 | 0 violations |
| Telemetry | finite pair, pulse within ±3 and rate 45–150 bpm | 0 violations |
| Streaming | current and past only, 6-frame report delay | 0 violations |
| Coverage | 24 complete streams and 12 regimes | 24 and 12 |
| Integration | pinned readout and both model calls | passed |
| Reward | all checks pass | 1.0 twice |

## Wrong controls

The five implementations live in a-controls. The static estimator uses noise weighting, a rolling spectrum and held data during losses. The standalone alternative implements a clip filter and spectral estimator with its own entry point. The robust chirp control uses adaptive exposure and chromatic rejection, inverse variance, robust regional consensus and recursive residual energy. Its temporal model inverts the known gating, tracks frequency using a spectral bank and fits regularized quadratic phase with three harmonics and a local correction. The strongest control adds recursive two-channel calibration with a shared transfer, then rebalances the weights to match that corrected reading. It obeys every output invariant and runs the complete suite.

Keys in order are I for interference, P for pulse, S for slope, R for rate and B for blackout pulse. Failed regime counts are out of twelve. Exact printed values and exit evidence are in runs/*.log.

| Control | Pooled errors I / P / S / R / B | Pooled failures | Regimes failing any | Regimes failing ≥2 | Reward |
|---|---|---|---:|---:|---:|
"""
tags=['nop','standalone_bypass','decoupled_or_static','robust_chirp','strong_competent_baseline']
for tag in tags:
    d=read(tag)
    assert d['reward']==0
    if not d['family']:
        assert tag in tags[:2] and 'NotImplementedError' in (root/'runs'/(tag+'.log')).read_text()
        r+=table([tag,'No spatial output','Interface failure','—','—','0.0'])
    else:
        assert len(d['family'])==12
        counts=[len(fail(row,worst)) for row in d['family']]
        n=sum(x>=2 for x in counts)
        r+=table([tag,values(d['pool']),fail(d['pool'],pool),sum(x>0 for x in counts),n,'0.0'])
assert n>=4
r+="""
## Per-regime comparison

Each row pools two independent films. The final column lists violations of the public worst-case ceilings by the strong calibrated control.

| Regime | Oracle I / P / S / R / B | Strong I / P / S / R / B | Failures |
|---|---|---|---|
"""
families=['Respiratory drift','Yaw reversals','Asymmetric dimming','Rolling exposure','Speech','Crossing cadence','Screen transitions','Tremor','Moving reflection','Blink clusters','Shifting boundary','Intermittent vibration']
for i,(name,x,y) in enumerate(zip(families,ref['family'],d['family']),1):
    assert not fail(x,worst)
    r+=table([str(i)+' '+name,values(x),values(y),fail(y,worst)])
r+=f'\nThe strongest control exceeded at least one limit in all 12 regimes and two or more in {n}. The status field counts the latter. All five pooled errors exceeded their limits.\n'
(root/'A-REPORT.md').write_text(r)
status=dict(status='ready_for_b',task_id=root.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['Regional RGB optical attenuation and adaptive spatial weighting','Causal gated pulse and first-difference readout','Driven damped cardiac modes and fixed-delay pulse and rate estimation'],wrong_controls_failed=len(tags),strong_baseline_failed_regimes=n)
(root/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
print(hashes)
