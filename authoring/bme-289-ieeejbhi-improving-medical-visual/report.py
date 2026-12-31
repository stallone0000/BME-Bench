from pathlib import Path
import re,json,sys
t=Path(sys.argv[1])
names=['Covariance','Miss','False','Field','Spatial','Contrast']
limits=[[float(u) for u in col] for col in zip(*re.findall(r'^\| \w+ \| (0\.\d+) \| (0\.\d+) \|$',(t/'environment/CONTRACT.md').read_text(),re.M))]
assert len(limits[0])==6
def stats(label):
    text=Path(label+'.log').read_text()
    lines=text.splitlines()
    result=next(x for x in lines if x in ['1.0','0.0'])
    rec=dict(seconds=int(re.search('elapsed=(\\d+)',text)[1]),peak=int(lines[-1]),result=result)
    if 'mean ' in text:
        values=next(x for x in lines if x.startswith('mean ')).split()
        rec.update(digest=lines[-2].split()[0],measure=[list(map(float,values[1:7])),list(map(float,values[8:]))],
                   cases=[list(map(float,l.split()[1:])) for l in lines if re.match(r'^\d+ ',l)])
    return rec
runs=[stats(n) for n in ('dev1','dev2','unseen1','unseen2')]
assert all(x['result']=='1.0' for x in runs)
for a,b in [runs[:2],runs[2:]]:
    assert a['digest']==b['digest'] and a['cases']==b['cases']
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
wrong=[stats(n) for n in controls]
assert all(x['result']=='0.0' for x in wrong)
o=[]
def add(s):o.append(s)
add("""# Role A verification record

## Scope and engineering fit

This CPU task isolates pathology observation grounding and prediction of patch covariance from the paired vision and report work. The original language and image backbones are replaced by structured sentence descriptors and small log-attenuation difference images. This enables deterministic inference without clinical records, external tokenizers, proprietary weights, or convergence-dependent scoring. It is a reduced inference benchmark. It does not demonstrate full training, clinical utility or actual performance of a frontier agent. See PROVENANCE.md for the source trace.

Each regime has two sites. Each site has 128 paired calibration studies without masks, 256 report-only held-out studies and 256 paired stress studies. The verifier synthesizes focal and band-like projection changes, systematic per-lung distortion, gain, magnification, independent respiratory offsets, curved rib residuals, smooth subtraction bias, mottle, unreported findings and occasional line artifacts. IDs 0–11 respectively emphasize mixed residuals, strong misregistration, rib motion, noisy acquisition, strong bias, distractors, narrow bands, localization variability, minification, line artifacts, compounded gain drift, and compounded motion plus clutter.

The reference uses gated assignment, robust local polynomial registration and iterative elliptical moment estimation to calibrate both branches. It forecasts report-only spatial proxies and uses spectral rib regression, local nuisance projection, spatial search and a robust regularized nonlinear fit for the paired cohort. A support estimate combines signal and prior consistency. Projected keys and queries encode detector footprints. Detector-ordered visual embeddings compete with the empty slot for each report sentence. The task couples localization to attenuation estimation and to the support error in both directions.

The pinned source supplies the spatial multihead attention, batched sentence-to-visual attention and upper-triangle covariance operators in the two edited modules. The parent reads hash-verified source prefixes and invokes these on all returned features. It constructs spatial evidence, assessed support and reconstructed attenuation itself. Calibration images, report rows and probe images cross a pipe into the worker, which returns fixed-size floating arrays. Report-only output precedes access to the disjoint paired cohort. This separation and prefix check protect the ordinary grading path. The shared root container is not a security boundary against malicious submissions.

## Frozen runs

The authorized imaging base was built with the requested dev tag. The private run and trial scripts record Docker flags and mounting conventions. All runs used isolated containers with no network, two CPUs, thread caps of two, a 3 GiB memory and swap ceiling and no GPU. GPU reservation would add no benefit for these grids. The full pass has 24 sites, 6144 held-out projections and 6144 paired projections. The public example is a single shape fixture. Timing is informational. The only time limits are the documented generous timeouts.
""")
blind=Path('blindseed').read_text().strip()
add(f"Development seed 398. Independent seed {blind} was drawn after freezing the solver and limits. The stress check replaced only the root seed in a temporary verifier. Site two adds 10007. A prior pilot informed calibration and is excluded from these four runs. The earlier baseline missed too few regimes, so the final benchmark increases orientation and size variability and low-frequency subtraction bias, and measures individual conditional contrast as well as combined field fidelity.\n")
add('| Suite | Repeat | Reward | Elapsed s | Peak bytes |\n|---|---:|---:|---:|---:|')
for idx,r in enumerate(runs):
    add(f"| {['Development','Fresh'][idx//2]} | {idx%2+1} | {r['result']} | {r['seconds']} | {r['peak']} |")
add(f"\nIdentical unrounded metrics JSON hashes within each pair give {runs[0]['digest']} for development and {runs[2]['digest']} for fresh. Peak is cgroup memory.peak, including the worker and grader. Slowest observed full verify leaves {600/max(r['seconds'] for r in runs):.1f}× against 600 s.\n")
add("""## Quantitative gates

Headroom is 100 × (limit − observed) / limit for each upper bound. Worst is the maximum of the twelve regime means separately for each axis. The table reports the first of each identical pair.

| Gate | Axis | Limit | Development | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|""")
for j,kind in enumerate(['Pooled','Worst']):
    for i,axis in enumerate(names):
        val=[r['measure'][j][i] for r in runs[::2]]
        lim=limits[j][i]
        m=[100*(1-x/lim) for x in val]
        assert all(15<=x<=24 for x in m), (kind,axis,m)
        add(f'| {kind} | {axis} | {lim:.3f} | {val[0]:.7f} | {m[0]:.2f}% | {val[1]:.7f} | {m[1]:.2f}% |')
add("""
All four oracle runs satisfy every hard gate. The allowable violation count is zero for frozen reader integrity, finite arrays and shapes, mass and pixel bounds, normalization and complete site coverage. Each run had 24/24 sites and 12/12 regimes, with zero violations. A percentage margin is undefined for these binary gates.

## Wrong controls

The standalone implementation solves into an independent directory and runs its smoke test successfully, leaving the actual workspace unchanged. The static control uses the full calibration but never interrogates the test image. The strong control shares the complete oracle calibration, covariance prediction, rib regression and output representation. Its independent localization uses three-scale oriented high-pass matched filters, noise and amplitude uncertainty, position priors, quadratic subpixel refinement, gain shrinkage and soft no-match odds. It is scored through the identical frozen reader.

| Control | Reward | Elapsed s | Pooled failures or stop | Regimes over any cap | Regimes over ≥2 caps |
|---|---:|---:|---|---:|---:|""")
def fails(values,lim):
    return [n for n,x,l in zip(names,values,lim) if x>l]
for label,r in zip(controls,wrong):
    if 'measure' in r:
        why=', '.join(fails(r['measure'][0],limits[0]))
        counts=[len(fails(row,limits[1])) for row in r['cases']]
        anyfail=sum(x>0 for x in counts)
        multi=sum(x>=2 for x in counts)
    else: why,anyfail,multi='Untouched forecast entry point','—','—'
    add(f"| {label} | {r['result']} | {r['seconds']} | {why} | {anyfail} | {multi} |")
assert multi>=4
add('\n| Control or strong regime | '+' | '.join(names)+' | Caps exceeded |\n|---|'+'---:|'*6+'---|')
for key,row in [('Static pooled',wrong[2]['measure'][0]),('Strong pooled',wrong[3]['measure'][0]),*enumerate(wrong[3]['cases'])]:
    errors=fails(row,limits[int(isinstance(key,int))])
    add(f"| {key} | "+' | '.join(f'{x:.6f}' for x in row)+' | '+(', '.join(errors) or '—')+' |')
add('\nThe status count conservatively includes only regimes where the strong control exceeds two or more separate worst-regime ceilings. The dev1, dev2, unseen1, unseen2 and control logs retain the individual measurements. The public handoff records the immutable file hashes.\n')
Path('A-REPORT.md').write_text('\n'.join(o))
seed=json.loads(Path('seed_spec.json').read_text())
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['paired radiographic projection calibration','report-conditioned interpatch covariance','visual query spatial attention','within-study observation alignment and absence estimation','attenuation reconstruction under subtraction artifacts'],wrong_controls_failed=4,strong_baseline_failed_regimes=multi)
Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
