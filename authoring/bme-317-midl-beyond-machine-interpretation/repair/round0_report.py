import re, json
from pathlib import Path
from ast import literal_eval
seed=json.loads(Path('seed_spec.json').read_text())
mnames=['QRS','Surrounding waves','Slope','Correction','Confirmation']
threshold=[.079,.133,.104,.780,.805]
worst=[.095,.152,.120,.735,.790]
def parse(name):
    lines=Path('evidence',name).read_text().splitlines()
    vals=[l for l in lines if re.match(r'^(\d+|pooled) ',l)]
    score=[list(map(float,l.split()[1:6])) for l in vals]
    locks=[literal_eval(l[l.index('['):]) for l in vals]
    tm=float(re.search(r'real\s+0m([0-9.]+)s','\n'.join(lines))[1])
    return score,locks,tm,int(lines[-1])/2**20,lines[-2]
r=['''# Round 0 engineering report

## Fit and integration

The selected branch uses the paper’s paired diagnosis correction mechanism. One trial generates 1,728 independent ten-second ECGs across twelve sites with 648 support and 1,080 query reports. A variable frontal vector drives six limb potentials satisfying the limb identities. The chest progression, late forces, atrial waves, repolarization, beat amplitude, width and vector rotation vary. Contamination is applied after synthesis. Machine annotations use biased angular and duration measurements and morphology errors. Expert references are simulated nominal phenotypes. The time marks are given. There are no patient records or clinical validation claims.

The original lines 55–93 in NegCLIP/ecg_data_detail.py and 47–67 in NegCLIP/ecg_loss_detail.py were compared verbatim with the corresponding task modules. The worker executes the original filter and normalization chain on every input. Each restored beat contributes to both physical checks and the site encoder. The scorer loads the hash-checked original loss body separately, groups canonical statements by field and optimizes a small regularized projection on the support set for each site and field. Both directional terms and the machine-only penalty enter the gradient. The two fields use disjoint three-statement vocabularies. This replaces large-scale neural training with a deterministic CPU readout. See PROVENANCE.md for the exact scope.

The oracle estimates baseline anchors around variable rhythm, restores physical units, suppresses spatial noise in a robust template, fits beat-specific dilation, rotation, amplitude and timing by iteratively reweighted regression, and enforces limb geometry. Its descriptors preserve frontal direction and terminal precordial polarity. Excess smoothing damages QRS slopes, while weak filtering contaminates low-amplitude waves. Collapsing to a common beat discards the changes the score measures. Directional information is needed to protect report credit.

## Measurement

Harbor 0.28.0 loaded the task configuration. The tagged ARM64 image was built locally, with two CPUs, no network, no GPU and a 3 GiB cgroup limit on each manual run. The script run records shell time for test.sh and cgroup memory. The single smoke batch returned shapes (2,9,12,156), (2,4), (2,40) under the oracle. All evidence files are under evidence/. The fresh suite changed only the seed from 8062571 to 395671123 after thresholds were fixed. All signal and label draws were regenerated. No thresholds were retuned.

| Run | Reward | Full verifier s | Peak MiB | Timeout multiple |
|---|---:|---:|---:|---:|''']
runs={}
for name in ['dev-1','dev-2','395671123-1','395671123-2']:
    sc,lk,tm,mb,reward=parse(name)
    assert len(sc)==13 and all(all(row) for row in lk) and reward=='1.0' and tm<120 and mb<3072
    r.append(f'| {name} | {reward} | {tm:.3f} | {mb:.2f} | {600/tm:.1f}× |')
    runs[name]=sc
for name in ['dev','395671123']:
    assert runs[name+'-1']==runs[name+'-2']
r.append('''
Each repeated run reproduced every printed site value and pooled value exactly. The first three axes are ceilings, the final two floors. Margins use the signed distance into the passing region divided by the threshold. Site margins use the limiting site independently per axis.

| Lock | Axis | Limit | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|''')
for tag,limits in [('Pooled',threshold),('Worst site',worst)]:
    for j,limit in enumerate(limits):
        cells=[]
        for key in ['dev-1','395671123-1']:
            table=runs[key]
            value=table[-1][j] if tag=='Pooled' else (max if j<3 else min)(row[j] for row in table[:-1])
            margin=100*(1-value/limit)*(1 if j<3 else -1)
            assert 15 <= margin <= 24, (tag,key,j,margin)
            cells.append(f'{value:.7f} | {margin:.2f}%')
        r.append(f'| {tag} | {mnames[j]} | {limit:.3f} | '+ ' | '.join(cells)+' |')
r.append('''
| Discrete gate | Required | Dev each | Fresh each |
|---|---|---|---|
| Source integrity | 4/4 | pass | pass |
| Both hooks, valid shapes, finite bounds and all four limb equalities | zero violations | 0 | 0 |
| Site locks | 60/60 | 60 | 60 |
| Pooled locks | 5/5 | 5 | 5 |

## Negative controls

The untouched and standalone controls leave required hooks unimplemented. Static filtering uses band limitation and a limb projection. The competent baseline adds robust diastolic detrending, detection of lost samples, iterative robust centering, eigenvalue shrinkage of beat residuals and region-specific smoothing. Both have the oracle descriptors. The extra spectral ablation keeps the oracle restoration and uses standardized magnitude, range and band energy features. This isolates the effect of losing signed morphology.

| Control | Reward | QRS | Surround | Slope | Correct | Confirm | Sites failing any | Sites failing ≥2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|''')
for name in ['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','spectral_ablation']:
    sc,lk,tm,mb,reward=parse(name)
    assert reward=='0.0'
    if not sc:
        assert 'NotImplementedError' in Path('evidence',name).read_text()
        r.append(f'| {name} | 0.0 | hook failed | — | — | — | — | — | — |')
        continue
    counts=[5-sum(v) for v in lk[:-1]]
    scores=' | '.join(f'{v:.7f} {"P" if ok else "F"}' for v,ok in zip(sc[-1],lk[-1]))
    r.append(f'| {name} | 0.0 | {scores} | {sum(x>0 for x in counts)} | {sum(x>=2 for x in counts)} |')
    if name=='strong_competent_baseline':
        strong=sum(x>=2 for x in counts)
        failmatrix=lk[:-1]
        assert strong>=4 and sum(lk[-1])<=3
r.append('''
P and F denote pooled pass and fail. The strong baseline missed the following site limits.

| Index | Site emphasis | Failed axes |
|---:|---|---|''')
for i,v in enumerate(failmatrix):
    title=['Respiratory drift','Muscle bursts','Contact interruption','Displacement transients','Beat modulation','Line pickup','Gain dispersion','Wander and muscle','Intermittent loss and modulation','Interference and motion','Muscle and gain','Mixed stress'][i]
    r.append(f'| {i} | {title} | '+', '.join(a for a,b in zip(mnames,v) if not b)+' |')
r.append('''
The contract fixes sample origin, window endpoints, filter implementation, support split, label conventions, aggregation weights and inclusive comparisons. Scores use probabilities without ranking ties. No interpolation, latency convention or causal lookahead is implicit. The experiments measure these controls and the two generated suites only. No frontier agent trial was conducted.''')
Path('A-REPORT.md').write_text('\n'.join(r)+'\n')
status=dict(status='ready_for_b', task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['12-lead ECG filtering and beat restoration','Limb potential consistency and morphology estimation','Paired expert positives and machine-only negatives for diagnosis transfer'],wrong_controls_failed=5,strong_baseline_failed_regimes=strong)
Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
