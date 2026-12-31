from pathlib import Path
import ast, json, re
a = Path(__file__).resolve().parent
task = a.parents[1]/'tasks'/a.name
verify = (task/'tests/verify.py').read_text()
def bounds(k):
    return ast.literal_eval(verify.split(k+' = np.array(')[1].split(')')[0])
mean, worst = bounds('MEAN'),bounds('MAX')
labels = ['Anchor','Missing','Edge','Cine','Blood','Regional area']
controls = ['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
runs = ['dev1','dev2','fresh1','fresh2']
def parse(name):
    s=(a/'results'/(name+'.log')).read_text()
    wall,peak,reward=re.search(r'seconds (\d+) peak (\d+) reward ([01]\.0)',s).groups()
    assert reward==('1.0' if name in runs else '0.0')
    d=dict(wall=int(wall),peak=int(peak),reward=reward)
    if 'digest ' in s:
        for tag in ('mean','max','digest',*map(str,range(12))):
            v=re.search('^'+tag+' (.+)$',s,re.M)[1]
            d[tag]=v if tag=='digest' else ast.literal_eval(v)
    return d
r={n:parse(n) for n in runs+controls}
for n in ('dev','fresh'):
    for key in ('digest','mean','max',*map(str,range(12))):
        assert r[n+'1'][key]==r[n+'2'][key]
assert r['fresh1']['digest']!=r['dev1']['digest']
assert all(r[n]['wall']<=120 and r[n]['peak']<=3*2**30 for n in runs)
lines=[]
p=lines.append
p("""# Round 0 engineering report

## Decision and scope

Ready for independent review. This is an offline cardiac short-axis cine reconstruction benchmark on the specified ARM64 imaging base. The published training pipeline requires restricted data and unavailable trained weights. The task retains adjacent-image conditioning, multistep latent noise prediction, decoding and two rounds of recursive interpolation with a small frozen phantom model. The seed requests GPU availability. CPU execution met both limits so the task reserves zero GPUs. No external data, downloads, clinical checkpoints or verifier-time fitting are involved.

## Execution and grounding

The private provenance map identifies exact sections, source locations and changes. Each exam has two full complex Cartesian segmented acquisitions of five synchronized short-axis planes. Rows within each four-line group have different shot IDs. Independent phase ramps vary through the heartbeat, and complex noise and impulsive interference obscure the clean anchors. Each missing plane must be estimated from surrounding recovered or generated planes. The output has 17 × 8 × 64 × 64 real-valued voxels. Ground truth is a separately rendered dense biventricular phantom with moving cavities, variable wall, partial volume, papillary structures, inhomogeneity, contraction and rotation. No ground truth, labels or motion fields enter inference.

The 12 zero-based profiles in tests/phantom.py cover moderate motion, large offset, low contrast-to-noise with weak contraction, thick wall, thin wall with dilation, fast contraction with phase distortion, enlarged right cavity with RF interference, strong torsion, high noise with drift, asymmetric enlargement with curvature, thick wall with vigorous contraction, and combined drift, torsion and interference. Two independent size and contrast strata per profile yield 24 exams per run. A regime score averages its two exams. The second lock is the maximum of these 12 regime scores. Six pooled and six maximum comparisons must all pass.

The solver edits Volume.recover and CineInterpolator.forward. The grader normalizes away just these two method bodies, checks the remaining engine and filter hashes, runs student methods in a separate worker and passes only dense numeric buffers back to the trusted engine. The parent runs the adapted upstream Volume.upsample, paired preparation, schedule construction, deterministic reverse iterations, decoding and interleaving. The worker cannot supply final missing images to the grader. Each exam generates 32 then 64 midpoints, with four reverse iterations per batch. That is 9,216 conditional image evaluations per suite. Level 1 depends on the actual decoded level 0 images. The bypass control supplies an independent cubic reconstruction entry point and fails at the required recovery method.

An instrumented Docker cross-check in crosscheck.py confirmed eight sampler iterations and 384 conditional image evaluations for an exam, exact reuse of decoded midpoints, and agreement of all six scores with independent reductions to 1e-13 absolute and relative tolerance. See results/crosscheck.log.

The frozen model uses a three-channel local transform and learned patch context to predict noise from paired images, latent state and noise level. Private train.py uses seed 513, deterministic CPU execution and a separate synthetic patch distribution. Training produced 19,003 float32 state values, serialized in state-dict order without metadata. Reconstruction uses no stochastic sampling. This tests the inference mechanism with reduced spatial and model scale. Performance on clinical scans is unknown.

## Reference

The acquisition stage forms a graph from direct and conjugate Fourier observations. Integer translation searches initialize a robust circular phase fit with temporal projection. Complex robust combination and overlap-add transform shrinkage balance noise against boundary detail. The second stage estimates the location, scale and relative orientation of both ventricular blood pools across the cine stack. Temporal regularization and continuous through-plane trajectories drive separate local image warps. Intensity compensation reduces the prior's tendency to expand the bright region. The frozen network consumes both warped views from a zero initial state. A biased first generation also changes the next round's estimates. The outcome trades anatomical detail against temporal coherence, intensity fidelity and regional blood area.

## Calibration

The development seed is 71131. After fixing the method, bounds and profiles, the independent run changed only the seed to 4980173. All values below are errors. Headroom is 100 × (cap − observed) / cap. Comparisons use full precision. The worst column measures the binding regime for each axis independently.

|Lock|Axis|Cap|Dev|Margin|Fresh|Margin|
|---|---|---:|---:|---:|---:|---:|""")
for tag,cap in [('mean',mean),('max',worst)]:
    for i,label in enumerate(labels):
        row=f'|{tag}|{label}|{cap[i]}|'
        for name in ('dev1','fresh1'):
            score=r[name][tag][i]
            margin=100*(1-score/cap[i])
            assert 15<=margin<=24,(tag,label,margin)
            row+=f'{score:.7g}|{margin:.2f}%|'
        p(row)
p("""
All 24 exams in each reference run passed the discrete checks for finite CPU float32, dimensions, conditioning range [0,1], initial state range [−10,10], output range [0,1] and exact anchor preservation. There is no numerical slack for these boolean checks. The public smoke passed before implementation in import mode and after installation in hook mode.

## Docker evidence

|Run|Seconds|Peak MiB|600 s factor|Reward|
|---|---:|---:|---:|---:|""")
for name in runs+controls:
    d=r[name]
    p(f"|{name}|{d['wall']}|{d['peak']/2**20:.1f}|{600/d['wall']:.1f}×|{d['reward']}|")
p(f"""
Both repetitions of each suite returned identical volume bytes and regime scores. Development SHA-256 was `{r['dev1']['digest']}`. Fresh SHA-256 was `{r['fresh1']['digest']}`.

The private full, check and run scripts record the exact build tag and resource flags. Runs used network isolation, two CPUs, the four requested thread variables and a 3 GiB cgroup limit with no extra swap. Peak comes from memory.peak for the whole container and includes both processes. Seconds include interpreter startup and use the shell's whole-second clock. The inner 570 second guard and Harbor's 600 second timeout both exceed four times the longest reference run. Validation used direct Docker runs of tests/test.sh. No frontier-agent trial is claimed.

## Control discrimination

The untouched workspace and standalone reconstruction both hit the unimplemented recovery hook. The static control averages magnitude images and supplies unregistered endpoint conditioning. The strong solver gets the full reference acquisition estimator, including robust phase recovery, temporal modeling, complex fusion and transform shrinkage. It uses bidirectional multiscale dense polynomial optical flow, iterated halfway inverse mapping, consistency weighting, original-view blending and intensity calibration with the same frozen generator. It is evaluated through the same methods and receives no penalty for code structure.

|Control or cap|Anchor|Missing|Edge|Cine|Blood|Regional area|
|---|---:|---:|---:|---:|---:|---:|""")
for name,values in [('Pooled cap',mean),('Static pooled',r[controls[2]]['mean']),('Strong pooled',r[controls[3]]['mean']),('Regime cap',worst)]:
    p('|'+name+'|'+'|'.join(f'{v:.7g}' for v in values)+'|')
failed=0
for j in range(12):
    values=r[controls[3]][str(j)]
    failures=sum(v>cap for v,cap in zip(values,worst))
    failed+=int(failures>=2)
    p('|Strong '+str(j)+'|'+'|'.join(('**' if v>cap else '')+f'{v:.7g}'+('**' if v>cap else '') for v,cap in zip(values,worst))+'|')
assert failed>=4
assert sum(v>cap for v,cap in zip(r[controls[3]]['mean'],mean))>=2
p(f'\nBold cells exceed regime caps. The strong control exceeds at least two axes in {failed} of 12 regimes. Full precision logs are under results/. The benchmark establishes mechanical separation from these controls. Independent solver difficulty remains for Role B.\n')
(a/'A-REPORT.md').write_text('\n'.join(lines))
seed=json.loads((a/'seed_spec.json').read_text())
status=dict(status='ready_for_b',task_id=a.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['segmented cine MR shot motion estimation and complex reconstruction','paired conditional latent denoising','recursive through-plane ventricular reconstruction','cine and blood-pool morphology evaluation'],wrong_controls_failed=4,strong_baseline_failed_regimes=failed)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
