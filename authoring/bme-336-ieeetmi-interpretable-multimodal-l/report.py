from pathlib import Path
import json,ast
base=Path(__file__).resolve().parent
t=base.parents[1]/'tasks'/base.name
spec=json.loads((base/'seed_spec.json').read_text())
limits=[ast.literal_eval(l.split('np.array(')[1][:-1]) for l in (t/'tests/verify.py').read_text().splitlines() if l.startswith(('POOL=','WORST='))]
axes=['Pose','Intensity','Boundary','Dynamics','Joint features']
families=['Irregular line phase','Respiratory step','Oblique exam','Sparse sampling','Frequent faulty reads','High noise','Large loading change','Midcycle fault burst','Detector outliers and jitter','Combined shift, burst and noise']
def load(name):
    lines=(base/'logs'/(name+'.txt')).read_text().splitlines()
    d=next((json.loads(x) for x in lines if x.startswith('{')), {})
    d['reward']=float(next(x for x in lines if x.startswith('reward')).split()[1])
    d['peak']=int(lines[-1].split()[-1])/2**20
    return d
runs=['dev3','dev4','recheck','recheck2']
ctrl=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
ref=[load(x) for x in runs]
cs=[load(x) for x in ctrl]
def exceeded(x,c):
    return [k for k,v,l in zip(axes,x,c) if v>l]
def vec(x):return ', '.join(f'{v:.7f}' for v in x)
def fmt(xs):return ' | '.join(f'{v:.7f}' for v in xs)
assert all(r['reward']==1 and r['elapsed']<=120 and r['peak']<=3072 for r in ref)
assert all(r['reward']==0 for r in cs)
assert ref[0]['regimes']==ref[1]['regimes'] and ref[2]['regimes']==ref[3]['regimes']
bad=[exceeded(x,limits[1]) for x in cs[-1]['regimes']]
k=sum(len(x)>=2 for x in bad)
assert k>=4
table=[]
def line(s=''): table.append(s)
line("""# Role A acceptance record

## Scope and execution

The pinned code fits three-point scanner-to-reference similarities, inverse-warps stacks and masks frames. The paired acquisitions are synthetic follow-up exams with short-axis and four-chamber blood pools, atrial filling, ventricular contraction, septal displacement, myocardial thickness, papillary structures and extracardiac landmarks. Motion acts before row sampling in Fourier space. Unobserved lines, intershot phase ramps and thermal noise combine with uncertain detector locations. Within each family the four longitudinal change variables are stratified with independent random permutations and jitter. No hospital data or diagnostic validity is assumed.

The implementation retains reg_img_stack and mask_img_stack in environment/operators.py. The extension in preprocess_reg.py supplies one transform per phase and an additive image correction. The parent replays both upstream operators from the raw measured data, ignoring any claimed registered image. It independently joins views using the cleaned concatenation block and applies the paper's three mode products to the image error and prior change. The fixed orthonormal projection replaces fitting a cohort-specific basis. This tests registration and imaging biomarker preservation, not PAWP prediction, EHR feature selection or model training. See PROVENANCE.md for boundaries.

The reference uses robust landmark initialization, a multiscale Fourier residual fit with a shared rotation/scale block and time-varying translations, translation reacquisition, then alternating correction of the shared coordinate frame using peripheral structure and reconstruction of changing anatomy. The bilinear pull and scatter transpose support weighted normal equations with spatially varying change sensitivity, cyclic temporal regularity and outlier weights for phase-encode lines. The result depends on both motion and the measured complex data. The oracle emits additive residuals against the upstream warped stacks.

The parent streams only the specified acquisition arrays to a separate worker, reads fixed-size real output, checks finite values, bounded orientation-preserving geometry, correction and image ranges, then scores every study. The original operators are digest-checked. This is cooperative offline evaluation inside the Harbor main container, without a separate security sandbox.

## Mechanical replication

Private run.sh applies the requested image tag, CPU and thread limits, disabled network, auto-removal and a 3 GiB cgroup limit. The final dev key is 28471. Pose ceiling calibration deserves separate attention. The first validation cohort (391857) had a 0.137340 px worst-group loss, passing the original 0.150 px ceiling with 8.44% margin. Raising it to 0.163 px gave an excessive 30.15% margin on newly drawn cohort 815969. The final ceiling is 0.149 px. The latter cohort was unseen by the algorithm and contributed to the final threshold decision. Its first raw run used the looser ceiling, its second uses the final ceiling. The measured arrays are identical. Final independent replication used a third key 65973 generated after threshold lock, changing only KEY in the verifier. All tables below use that fresh cohort and the dev cohort under the final grader limits. Cohort 391857 still passes but has only 7.83% worst-pose margin under the final ceiling. The calibration did not change the numerical solver. Each run generates all 100 studies and evaluates 4,000 acquired frames. The two runs of each suite produced exactly equal per-family floating point metrics. Internal timeout 550 s, Harbor timeout 600 s. Timing below covers study generation, worker startup, inference and scoring. Container launch and interpreter imports precede the timer. Memory is cgroup memory.peak.

| Run | Reward | Seconds | MiB peak | Harbor factor |
|---|---:|---:|---:|---:|""")
for n,r in zip(runs,ref):
    line(f"| {n} | {r['reward']} | {r['elapsed']:.2f} | {r['peak']:.2f} | {600/r['elapsed']:.2f}× |")
line("""
## Thresholds and margins

Margin is 100 × (limit − observed) / limit. Worst denotes the maximum group mean separately on each axis. Hard format, physical and completion checks are binary and must all pass. All 100 studies passed those checks in each run. Discrete checks have no numerical slack.

| Lock | Metric | Limit | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|""")
for j,lock in enumerate(['Pooled','Worst']):
    for i,a in enumerate(axes):
        l=limits[j][i]
        row=f'| {lock} | {a} | {l} |'
        for r in ref[::2]:
            value=r['mean'][i] if not j else max(x[i] for x in r['regimes'])
            h=(1-value/l)*100
            print(lock,a,round(h,2))
            assert 15<=h<=24
            row+=f' {value:.7f} | {h:.2f}% |'
        line(row)
line("""
## Controls

The untouched workspace and the standalone control use the same entry point. The latter installs the entire inverse solver beside the entry point, leaving the integrated module untouched. The static implementation estimates regularized, uncertainty-weighted landmark similarities and blends the two warped acquisitions with the prior. The strong solver uses a complete bilinear forward/adjoint pair, robust Gauss–Newton fitting of all phases within each repeat, and three rounds of line reweighting with edge-conditioned, temporally regularized conjugate gradients. It lacks joint refinement of pose against reconstructed anatomy. All controls are private under a-controls. The additional prior-only probe was exploratory and is excluded from the four controls.

| Control | Reward | Physical/schema checks | Pooled failures | Groups failing ≥2 |
|---|---:|---|---|---:|""")
for n,r in zip(ctrl,cs):
    valid='mean' in r
    failed=', '.join(exceeded(r['mean'],limits[0])) if valid else 'not scored'
    count=sum(len(exceeded(x,limits[1]))>=2 for x in r['regimes']) if valid else 'not scored'
    line(f"| {n} | {r['reward']} | {'pass' if valid else 'fail'} | {failed} | {count} |")
line()
line('Strong control misses two or more group ceilings in '+str(k)+' groups. All figures below are displayed rounded. The JSON lines in logs contain full precision.')
for n,r in zip(['Dev','Fresh','Static','Strong'],[ref[0],ref[2],cs[2],cs[3]]):
    line()
    line('### '+n)
    line()
    line('| Group | Pose | Intensity | Boundary | Dynamics | Joint | Misses |')
    line('|---|---:|---:|---:|---:|---:|---|')
    for f,x in zip(families,r['regimes']):
        line(f"| {f} | {fmt(x)} | {', '.join(exceeded(x,limits[1])) or 'none'} |")
    line(f"| Pooled | {fmt(r['mean'])} | {', '.join(exceeded(r['mean'],limits[0])) or 'none'} |")
(base/'A-REPORT.md').write_text('\n'.join(table)+'\n')
status=dict(status='ready_for_b',task_id=base.name,subdomain='T06_CPS',stack='physics-robotics',gpu_required=False,repo_url=spec['repo_url'],commit_sha=spec['head_sha'],real_system_mechanisms=['landmark-guided cine stack registration','motion-aware inverse reconstruction from corrupted Cartesian acquisitions','paired spatiotemporal tensor feature preservation'],wrong_controls_failed=4,strong_baseline_failed_regimes=k)
(base/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
