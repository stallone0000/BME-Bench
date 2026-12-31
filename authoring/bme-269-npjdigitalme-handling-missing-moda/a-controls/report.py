import os, re, json, ast, hashlib
from pathlib import Path
a=Path(os.environ['a'])
t=Path(os.environ['t'])
d=a/'locked'
spec=json.loads((a/'seed_spec.json').read_text())
src=(t/'tests/evaluate.py').read_text()
pool,cap=[ast.literal_eval(re.search(key+r' = np.array\((.*)\)',src)[1]) for key in ['POOL','CAP']]
axes=['Transfer','Early','Late','Order','Withdrawal']
controls=['nop','standalone_bypass','decoupled_or_static','adaptive_ridge','strong_competent_baseline']
def read(run):
    log=(d/(run+'.log')).read_text()
    reward=re.search('reward ([01].0)',log)[1]
    peak=int(re.search('peak (\\d+)',log)[1])
    m,s=re.search(r'real\s+(\d+)m([0-9.]+)s',log).groups()
    secs=int(m)*60+float(s)
    values={line.split()[0]:[float(z) for z in line.split()[1:]] for line in log.splitlines() if re.match(r'^(mean|max|\d\d) ',line)}
    assert peak<3*1024**3
    return values,reward,secs,peak
def fmt(v):return ' | '.join(f'{x:.8f}' for x in v)
def margins(v,c):return [100*(1-x/y) for x,y in zip(v,c)]
def fails(row,c):return [k for k,x,y in zip(axes,row,c) if x>y]
report=['''# Role A engineering report

## Fit and boundaries

T11_BHI, neuro-signal. The offline target begins at the cached modality interface, an explicit deployment option discussed in the manuscript. The historical outcome clock, paired acquisition and clean central counterfactual are synthetic. They model instrument transfer and nonrandom missingness, with no patient record, vision checkpoint, hospital access or training dependency. The 16-channel descriptors and frozen head are compact surrogates. Scores measure engineering agreement with a reference service. They do not estimate actual survival accuracy or reproduce the reported clinical C-index.

The upstream numeric tokenizers, feature embedding, attention, multihead projections and multimodal gather, scatter and concatenation execute in the grader for central and restored inputs. An immutable SHA-256 check fixes the model. The upstream Cox loss in the editable survival module retains the event-weighted partial likelihood with a vectorized risk matrix. The reference uses it for historical calibration. An independent implementation in the verifier solves the central score equation grouped by time. See PROVENANCE.md for section and source details, licensing and changes.

## Coupling and controls

Each draw has 512 paired QC profiles, 1,024 historical patients and 1,536 evaluation patients. Latent burden, frailty and grade influence correlated descriptors and recording availability. A hidden acquisition phase shifts technical factors and changes localized failure frequencies. Scanner loadings, patient profiles, censoring and all local errors are resampled in each draw. The reference separates biology from paired nuisance variation, recovers observed coordinates by competing sparse and continuous robust fits, then calibrates on tied, right-censored outcomes. A separate numerical worker sees one modality per call. Only the grader holds audit references in its own memory. Full support preservation, bounded values, calibrated parameter ranges, finite monotone survival and integrity checks are mandatory. The grader measures opposing early and late error costs, historical comparable-pair disagreement and intervention fidelity in addition to transfer error. Three draws per regime give 36 panels and 92,160 patients per suite.

Regimes 00–11 stress archival coverage, outside planning scans, scarce tissue, digital referral, thin charts, reconstruction shift, stain shift, mixed referrals, focal extraction errors, short follow-up, advanced disease mix and earlier disease mix. See tests/cohort.py in the private evaluation package for exact distributions.

The initial single robust fit left too little separation from robust subspace recovery. The reference now uses predictive leverage to distinguish bad readings from large genuine responses. A preflight using seed 9205173 passed but exposed small margins on early errors and fluctuating raw ranking disagreement. Final thresholds use RMS sign disagreement and separate costs for early and late survival errors. The final independent runs below resample all random quantities and use the same limits as development. No stress seeds are shipped publicly.

## Final measured results

Headroom is 100 × (limit − error) / limit. Each metric must meet both locks. Values below are the eight decimals emitted by the verifier. Comparisons use full precision.

| Suite and lock | Transfer | Early | Late | Order | Withdrawal |
|---|---:|---:|---:|---:|---:|''']
for title,v in [('Pooled limit',pool),('Regime limit',cap)]:report.append(f'| {title} | {fmt(v)} |')
resources=[]
for run in ['dev','unseen']:
    v,r,s,p=read(run+'1')
    w,z,u,q=read(run+'2')
    assert v==w and len(v)==14 and r==z=='1.0' and max(s,u)<120
    for k,c in [('mean',pool),('max',cap)]:
        head=margins(v[k],c)
        print(run,k,head)
        report.append(f'| {run} {k} | {fmt(v[k])} |')
        report.append(f'| {run} {k} margin | '+' | '.join(f'{x:.2f}%' for x in head)+' |')
    for j,secs,peak in [(1,s,p),(2,u,q)]:
        resources.append(f'| {run} {j} | 1.0 | {secs:.3f} | {peak} | {600/secs:.2f}× |')
report += ['''
| Run | Reward | test.sh seconds | Cgroup peak bytes | Timeout ratio |
|---|---:|---:|---:|---:|''',*resources,'''
Every run used two CPU cores, two threads per configured math library, no network and a 3 GiB cgroup limit with swap disabled. No GPU allocation or VRAM. The upstream CPU path is sufficient despite the GPU seed hint. Development starts at 379421, independent stress at 71519761. The three replica seeds increment by one, each combined with regime index. Both repeats matched every reported regime and pooled value. Binary invariants require 100% compliance with no slack. The time and memory limits are resource guards.

## Negative controls

The standalone control supplies a separate pooled-risk and censor-calibration predictor, leaving the actual integration points untouched. Like nop it fails at the missing restore implementation. Static uses panel median offset correction. Adaptive ridge uses paired multivariate covariance and conditional innovation reweighting. The strongest control separates clean and nuisance modes with iteratively clipped residual SVD and solves mask-specific latent regression by 14 Huber IRLS iterations. All three integrated controls use the same full historical calibration as the reference.

| Control | Reward | Transfer | Early | Late | Order | Withdrawal | Regimes failing ≥2 caps |
|---|---:|---:|---:|---:|---:|---:|---:|''']
for name in controls:
    v,r,s,p=read(name)
    assert r=='0.0'
    count=sum(len(fails(x,cap))>=2 for k,x in v.items() if k.isdigit())
    if name in controls[:2]:
        assert 'NotImplementedError' in (d/(name+'.log')).read_text()
    else:assert len(v)==14
    row=fmt(v['mean']) if v else '— | — | — | — | —'
    report.append(f'| {name} | {r} | {row} | {count if v else "interface failure"} |')
assert count>=4 and len(fails(v['mean'],pool))>=2
report+=['','Strong control by regime. Listed axes exceed the regime cap.','','| Regime | Transfer | Early | Late | Order | Withdrawal | Failed |','|---|---:|---:|---:|---:|---:|---|']
for k,x in v.items():
    if k.isdigit():report.append(f'| {k} | {fmt(x)} | {", ".join(fails(x,cap)) or "none"} |')
report+=['', '''## Integration and replay

The private probe checks bidirectional suppression, direct replay versus cached withdrawal, branch-context ablation and the independent tied-event solution. Recorded output follows.

```''',(d/'probe.log').read_text().strip(),'''```

The original and solved smoke fixture passed their expected checks. The Harbor task loader accepted the metadata. Full verification used the required manual Docker workflow. No frontier solver trial is claimed. Public hashes and anonymity review are in PUBLIC-HANDOFF.md. Private a-controls/run accepts oracle or a control name and a-controls/stress accepts the alternative starting seed. Rebuild the specified dev image first. The locked directory contains final logs. Earlier exploratory logs used provisional limits and do not represent final binary rewards.
''']
(a/'A-REPORT.md').write_text('\n'.join(report))
status=dict(status='ready_for_b',task_id=spec['task_id'],subdomain=spec['subdomain'],stack=spec['stack'],gpu_required=False,repo_url=spec['repo_url'],commit_sha=spec['head_sha'],real_system_mechanisms=['paired descriptor harmonization with nonrandom missingness','double-sided masked attention and intermediate multimodal fusion','right-censored partial likelihood and cumulative hazard calibration','modality withdrawal audit'],wrong_controls_failed=len(controls),strong_baseline_failed_regimes=count)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
