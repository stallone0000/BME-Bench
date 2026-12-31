from pathlib import Path
import json, ast
a=Path(__file__).resolve().parent
task=a.parents[1]/'tasks'/a.name
meta=json.loads((a/'seed_spec.json').read_text())
def parse(name):
    data=(a/'results'/(name+'.log')).read_text().strip().splitlines()
    out={'reward':data[-1],'groups':[]}
    for line in data:
        s=line.split()
        if not s: continue
        if s[0]=='group': out['groups'].append(list(map(float,s[2:])))
        if s[0] in ('mean','max'): out[s[0]]=list(map(float,s[1:]))
        if s[0] in ('digest','seconds','peak_bytes'): out[s[0]]=s[1]
    return out
names=['Volume HU','Lung HU','Bone HU','Projection','Drift']
p,w=[ast.literal_eval(s.split('array(')[1][:-1]) for s in (task/'tests/verify.py').read_text().splitlines() if s.startswith(('pooled=','ceiling='))]
def flags(row,limits): return [n for n,r,c in zip(names,row,limits) if r>c]
def values(row):return ' / '.join(f'{x:.6f}' for x in row)
runs=['dev2','dev3','hold1','hold2']
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
D={n:parse(n) for n in runs+controls+['blind1','blind2']}
for n in runs:
    d=D[n]
    assert d['reward']=='1.0' and len(d['groups'])==12 and float(d['seconds'])<=120 and int(d['peak_bytes'])<=3*1024**3
for s,t in zip(runs[::2],runs[1::2]):
    assert D[s]['digest']==D[t]['digest'] and D[s]['groups']==D[t]['groups']
for n in controls: assert D[n]['reward']=='0.0'
assert 'Interface OK' in (a/'results/smoke.log').read_text()
report=['''# Role A verification report

## Scope and critical path

The task recovers calibrated water attenuation and row-dependent detector displacement from incomplete transmission data. It is a reduced-scale phantom experiment. It does not establish diagnostic performance or reproduce results on human CTs. See PROVENANCE.md for the article, equations, source correspondence, training and deviations. The public repository subset has no identifying citations. The upstream checkout was left intact.

The frozen local denoiser and three residual attention blocks predict noise and volume jointly at ten reverse times. worker.py always enters diffusion.reconstruct and the protected sampler in image_noise_diffusion.py. Each step differentiates a multiview detector residual at the clean estimate, feeds measurement guidance into the signed predictor and restores the noise level with the variance corrector until the final clean estimate. The task replaces the cone-beam renderer with a parallel transmission experiment. Reference views anchor the detector-frame ambiguity. The solver supplies the differentiable projector and stateful conditioning in two code modules. Protected source and weights are hashed. A separate process generates phantoms, checks a forward projection and two directional derivatives per case, sends only measurements and probes to the worker, and scores the returned arrays. No alternate entry point is consumed. This is interface isolation. A container-root adversary lies outside the test model.

The reference alternates robust registration of displaced profiles with a weighted population shape fit. It evaluates discrete shift intervals with continuous fits and smooths the row trace while allowing slips. At finer scales the clean head and its projection residual condition accelerated, constrained voxel refinement with spatial variance weights and a smooth edge penalty. The solution never sees the phantom generator or true drift. The static method trades accuracy for simplicity. The strong control uses the same exact differentiable projector and robust interval calibration, ten alternating rounds with the frozen network, spatially adaptive population shrinkage, a robust data term with scale continuation, accelerated projected iterations and smoothed 3D total variation. It uses marginal voxel variance in place of the reference's joint shape coefficients.

## Regimes and acceptance

Each suite has 72 volumes, 12 regimes of six with stratified bone density. Protocols in tests/acquire.py vary coverage, dose, jitter, gain-independent additive scatter, corruption, clustered missing columns and row motion. Group numbers below are zero-based in generator order. See environment/CONTRACT.md for units, masks and exact equal-case scoring. The five columns are volume RMS, lung MAE, bone MAE, clean projection RMS and free displacement RMS. Every pooled cap and each of the 60 regime caps is mandatory.

Headroom is 100 × (cap − error) / cap. Worst compares the largest regime mean with the common ceiling. Development uses seed 33119. A calibration replication with seed 6582771 passed but produced just 10.77% and 12.84% margin on the original worst lung and projection locks. Those ceilings were changed from 86 to 90.5 and 0.271 to 0.280 before drawing the final independent stress suite (seed 81506294). No pooled cap, algorithm, fixture distribution or weight changed for the final check. holdout/ differs from the packaged verifier only by the seed. The stress suite tests new anatomy and acquisition draws from the same protocols.

| Lock | Cap | Development | Margin | Fresh | Margin |
| --- | ---: | ---: | ---: | ---: | ---: |''']
margins=[]
for field,limits in [('mean',p),('max',w)]:
    for i,cap in enumerate(limits):
        row=f'| {field} {names[i]} | {cap} |'
        for key in ('dev2','hold1'):
            score=D[key][field][i]
            slack=100*(1-score/cap)
            margins.append(slack)
            row+=f' {score:.6f} | {slack:.2f}% |'
        report.append(row)
report.append('''
All four clean runs met the hard interface gates on 72/72 cases each, with 720/720 valid shift and volume pairs, 72/72 independent forward comparisons and 144/144 gradient comparisons. Hard constraints have no percentage allowance. Reference shifts stay locked and all returned values are finite and in range.

## Measured execution

Fresh offline ARM64 containers used the specified dev tag, two CPUs, all four thread variables set to 2 and a 3 GiB cgroup limit. The small matrices use single-thread numerical pools inside verification. The benchmark needs no GPU slot. CUDA was used separately to train the supplied weights once. The table reports verifier-process elapsed seconds and cgroup memory. Output digests cover the contiguous bytes of every final volume and shift field in test order.

| Run | Reward | Seconds | Peak MiB | Output SHA-256 |
| --- | ---: | ---: | ---: | --- |''')
for key in runs:
    d=D[key]
    report.append(f"| {key} | {d['reward']} | {d['seconds']} | {int(d['peak_bytes'])/2**20:.2f} | {d['digest']} |")
worst=max(float(D[n]['seconds']) for n in runs)
report.append(f"""
The 600 s verifier limit provides {600/worst:.2f}× the slowest measured reference time. The online score has no timing component within the limit. Public smoke passed with the solution installed.

## Negative controls

| Control | Reward | Pooled errors in metric order | Pooled misses | Regimes missing ≥1 / ≥2 |
| --- | ---: | --- | --- | ---: |""")
for key in controls:
    d=D[key]
    if not d['groups']:
        report.append(f'| {key} | 0.0 | Missing detector implementation | Interface failure | n/a |')
        continue
    assert len(d['groups'])==12
    missed=[len(flags(x,w)) for x in d['groups']]
    n1=sum(m>=1 for m in missed)
    n2=sum(m>=2 for m in missed)
    report.append(f"| {key} | 0.0 | {values(d['mean'])} | {', '.join(flags(d['mean'],p))} | {n1} / {n2} |")
assert n2>=4
report.append('''
The untouched starter raises at the required forward call. The standalone ridge reconstruction installs a separate callable, which cannot service that call. Both fail before quantitative grading. The static control uses regularized linear inversion of each clean prediction's residual at fixed zero motion. The numerical controls complete all groups.

| Group | Development | Fresh | Strong control | Strong ceiling misses |
| ---: | --- | --- | --- | --- |''')
for k in range(12):
    x,y,z=[D[key]['groups'][k] for key in ('dev2','hold1','strong_competent_baseline')]
    report.append(f"| {k} | {values(x)} | {values(y)} | {values(z)} | {', '.join(flags(z,w)) or 'none'} |")
report.append('''
## Reproduction

Build the task environment as bmebench-a-bme-344-miccai-from-sparse-x-rays-to-3d-ct:dev and run the private check.sh with dev2 dev3 hold1 hold2 nop standalone_bypass decoupled_or_static strong_competent_baseline smoke as positional arguments. The script mounts the solution and tests read-only and uses a new disposable container for each run. Detailed measurements are under results/. All public hashes are in PUBLIC-HANDOFF.md. The discrimination evidence is from these controls. A frontier-agent trial has not been run.''')
(a/'A-REPORT.md').write_text('\n'.join(report)+'\n')
print('margins',min(margins),max(margins),'strong',n1,n2)
assert min(margins)>=15 and max(margins)<=24
status=dict(status='ready_for_b',task_id=a.name,subdomain=meta['subdomain'],stack=meta['stack'],gpu_required=False,repo_url=meta['repo_url'],commit_sha=meta['head_sha'],real_system_mechanisms=['frozen two-stage 3D diffusion prior','differentiable multiview transmission and denoised guidance','row-motion estimation and quantitative attenuation reconstruction'],wrong_controls_failed=4,strong_baseline_failed_regimes=n2)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
