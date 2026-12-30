from pathlib import Path
import hashlib, json, re, tomllib, subprocess
a=Path(__file__).resolve().parent
seed=json.loads((a/'seed_spec.json').read_text())
t=a.parents[1]/'tasks'/a.name
assert subprocess.check_output(['git','-C',str(a/'upstream-repo'),'rev-parse','HEAD'],text=True).strip()==seed['head_sha']
files=sorted(p for p in t.rglob('*') if p.is_file())
public=[p for p in files if p.parent==t or 'environment' in p.relative_to(t).parts]
assert len(public)==10 and len(files)==15 and not any(p.is_symlink() for p in files)
cfg=tomllib.loads((t/'task.toml').read_text())
assert cfg['environment']['gpus']==0 and 'environment' not in cfg['verifier']
for p in files:
    body=p.read_bytes().lower()
    for term in ('dbconformer','dual-branch convolutional','ziwei','hongbin','tianwang','xingyi','siyang','dongrui',
                 'ieee','jbhi','journal of biomedical','doi.org','10.1109','arxiv','biorxiv','2506.21140','github','gitlab',
                 'shiqilong','zhousongtang','hongyisen','stallone','spark-7873','labdata','/data/shared','pypi.tuna','mirrors.tuna',
                 'tsinghua.edu','hf-mirror','aliyun',seed['head_sha']):
        assert term.encode() not in body, (p,term)
    assert p.suffix in ('.toml','.md','.py','.sh','.bin','')
    if p.suffix!='.bin':
        assert not re.search(r'\b(Wang|Jia|He|Li|Wu)\b',p.read_text())
    else:
        assert p.stat().st_size==93749*4
handoff='''# Public handoff

SHA-256 covers the complete build context, instruction and manifest. The tree has no links, archives, embedded repository metadata, author headers, identifying source citations, paper identifiers, host or personal paths, private groups or mirror URLs. The source and binary scan covered the full task including tests and solution. No provenance or anonymity leaks were found. The license link is anonymous. The calibration data contains only numerical model state. No hidden session generators, controls or solutions enter the workspace.

CPU only. No GPU reservation or compose override. The image runs as root. One public smoke fixture checks import and interface. From the task root, verify the following manifest using sha256sum -c on the fenced block.

```text
'''
for p in public:
    handoff+=hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(t))+'\n'
(a/'PUBLIC-HANDOFF.md').write_text(handoff+'```\n')
logs=a/'results'
def run(name):
    return (logs/(name+'.log')).read_text().splitlines()
def rows(name):
    return [s.split() for s in run(name) if re.match(r'^(R\d\d|ALL) ',s)]
def values(row):
    return list(map(float,row[1:7]))
def bad(row):
    return [] if row[-1]=='-' else row[-1].split(',')
def peak(name):
    return int(run(name)[-1].split('=')[1])
controls=['nop','standalone_bypass','decoupled_or_static','cauchy','strong_competent_baseline']
for name in controls+['oracle1','oracle2']:
    assert run(name)[-2]==('0.0' if name in controls else '1.0')
    assert peak(name)<3*2**30
o=rows('oracle1')
assert len(o)==13 and o==rows('oracle2')
job=a/'harbor/local-oracle'
assert json.loads((job/'result.json').read_text())['stats']['evals']['oracle__adhoc']['metrics'][0]['mean']==1
assert [s.split() for s in next(job.glob('*/verifier/test-stdout.txt')).read_text().splitlines()[:-1]]==o
base=rows(controls[-1])
killed=[r[0] for r in base[:-1] if len(bad(r))>=2]
assert len(killed)>=4 and len(bad(base[-1]))>=2
report='''# Role A verification report

## System and critical path

A subject wears a 20-electrode cap over the motor strip. Twelve sessions each contain six chronological four-second, 256 Hz trials. Eight orthonormal spatial modes come from displaced softened radial sources. The phantom combines colored background, changing mu and beta rhythms, lateralized suppression and rebound. A known out-of-band calibration signal shares the electrode gain. Eye and muscle witnesses couple after gain. Their coefficients and contact gains vary within each window. Unmarked bursts, decaying transients, heteroscedastic noise, grouped erasures and censoring challenge both signal recovery and calibration. No labels enter the solver.

An erroneous reconstruction affects both the current trial and future normalization. Smoothing attenuates some outliers at the cost of oscillatory detail and temporal features. Interpolation that ignores the spatial modes changes the relative electrode contributions. Aggressive rejection also weakens contact calibration. The oracle jointly fits band-limited sources and contact curves. It uses a robust local residual statistic, linearizes the gain interaction, eliminates local nuisance coefficients, and solves the remaining system with spectrally conditioned conjugate gradients. Its prior retains the entire specified band. Neither case numbers nor hidden signals are used.

Stream calls the upstream online covariance update. Both calibrated encoder stacks, the electrode scorer and the classifier execute in Monitor. The worker traces all seven calls and the parent separately reconstructs the reference state and replays the model from the submitted signal. Both editable files must change. The base graph and checkpoint are digest-locked. A separate process exchanges fixed-size numerical arrays one trial at a time, without passing labels, clean targets or future samples. The two processes share the Harbor environment. Integration checks assume compliance with the rules against tampering with the test process.

The checkpoint was prepared on distinct phantom sessions. Clean inference gave 70/72 correct phantom labels with 61 confident margins. In a separate clean audit, zeroing the temporal or spatial feature changed the decision margin by RMS 5.612 or 0.270 respectively. Uniform electrode weights alone moved the margin by only 1.79e-5 RMS. The electrode distribution has its own fidelity lock because logits are relatively insensitive to this change. See audit.py and results/audit.log. These are bench observations only. No patient performance or treatment safety is inferred.

## Quantitative gates

All values are upper bounds. The session lock uses the maximum across the twelve sessions independently for each axis. Headroom is 100 × (limit − value) / limit. The last column gives the alternative denominator of oracle value. Every binding lock is between 15% and 24% under either convention.

| Lock | Axis | Oracle | Limit | Headroom | Relative to oracle |
|---|---|---:|---:|---:|---:|
'''
labels=['Scalp','Erased','Gain','Time states','Electrode TV','Logit margin']
bounds=[[.092,.150,.0196,.083,.000032,.162],[.120,.195,.037,.131,.000039,.308]]
for idx,vs in enumerate([values(o[-1]),list(map(max,zip(*(values(row) for row in o[:-1]))))]):
    for axis,v,cap in zip(labels,vs,bounds[idx]):
        h=100*(1-v/cap)
        h2=100*(cap/v-1)
        assert 15<=h<=24 and 15<=h2<=24
        report+=f'| {["Pooled","Worst session"][idx]} | {axis} | {v:.10g} | {cap:g} | {h:.2f}% | {h2:.2f}% |\n'
report+='''
Hard checks are exact pass/fail conditions. Percentage slack does not apply.

| Invariant | Requirement | Oracle 1 and 2 |
|---|---|---|
| Integrity and schema | Two changed files, frozen digests, finite arrays and tensors | Pass |
| Traced calls | One update and six component calls per trial | 72/72 each |
| Physical support | Absolute field ≤100 µV, gain within [0.45,1.60], spatial, frequency and gain projection residuals ≤1e-6 | 72/72 |
| Normalization | Symmetric online transform within 1e-6 | 72/72 |
| Network replay | Temporal and logit errors ≤2e-5, weight error ≤1e-7, nonnegative simplex within 1e-6 | 72/72 |
| Confident clean decision | No reversal or tie for absolute clean margin ≥3 | 0 violations out of 61 |

## Controls and evidence

The first two controls leave the integration points untouched. The standalone control implements and runs independent least-squares witness and pilot correction, gap interpolation, spectral projection and lateral power readout. The static control uses robust but constant coefficients and a separate gap filter. Cauchy uses 20 rounds of alternating robust calibration and masked preconditioned source inversion. The strongest control adds a colored spectral prior, smoother annealing and 32 rounds with 14 inner iterations. All three integrated controls use the specified online state, temporal and spatial branches, electrode normalization and classifier. They complete every regime. These are engineered controls. No model-agent trial was run.

| Run | Reward | Pooled axes failed | Sessions failing any axis | Sessions failing ≥2 axes | Reversals | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|
'''
for name in controls+['oracle1','oracle2']:
    r=rows(name)
    entries=[len(bad(r[-1])),sum(bool(bad(w)) for w in r[:-1]),sum(len(bad(w))>=2 for w in r[:-1]),r[-1][8]] if r else ['integration failure','—','—','—']
    report+=f'| {name} | {run(name)[-2]} | '+ ' | '.join(map(str,entries))+f' | {peak(name)/2**20:.2f} |\n'
report+='''
### Strong control by regime

| Session | Distinct stress | Scalp | Erased | Gain | Temporal | Attention | Margin | Misses |
|---|---|---:|---:|---:|---:|---:|---:|---|
'''
for r,kind in zip(base,['Sweat drift','Chewing','Packet outages','Contact pops','Weak pilot','Cap displacement','Blink train','Low rhythm power','High impedance noise','Cable swing','Lateral dropout','Fatigue slowing','Pooled']):
    report+='| '+r[0]+' | '+kind+' | '+' | '.join(r[1:7])+' | '+r[-1]+' |\n'
report+='''
## Reproduction

Run `bash benchmark.sh nop standalone_bypass decoupled_or_static cauchy strong_competent_baseline oracle1 oracle2` in this directory. Each control or oracle gets a fresh ARM64 container with two CPUs, 2800 MiB hard memory limit, swap disabled, no network, no GPU and automatic removal. The logs in results/ include the cgroup memory peak. The frozen checkpoint and one numerical thread per process remove evaluation-time training and scheduling variance. CPU speed made GPU reservation unnecessary despite the seed default.

The consecutive oracle verifications took 13.480 and 12.858 s, with identical reported scores in every session. The larger peak was 823,468,032 bytes (0.767 GiB) with zero VRAM. The 600 s verifier budget gives 44.5× the slower run, and even the inner 540 s guard gives 40.1×. A separate local Harbor 0.28.0 Docker oracle job also returned 1.0 with zero errors and identical metrics. Its verification took 13.036 s and its overall job took 27 s. See harbor/local-oracle/result.json and the trial verifier output.

The strongest control misses multiple limits in '''+', '.join(killed)+'''. The status count uses that stricter definition. Cleaning and licensing details are in PROVENANCE.md. Public hashes are in PUBLIC-HANDOFF.md.
'''
(a/'A-REPORT.md').write_text(report)
status=dict(status='ready_for_b',task_id=a.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['motor-strip EEG field restoration under time-varying contact gain and witness interference','chronological covariance alignment','temporal and electrode convolutional attention encoders','normalized electrode pooling and fused margin verification'],wrong_controls_failed=len(controls),strong_baseline_failed_regimes=len(killed))
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
