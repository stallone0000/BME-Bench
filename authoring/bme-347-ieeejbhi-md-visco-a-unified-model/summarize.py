from pathlib import Path
import json, re, sys
root=Path(__file__).resolve().parent
seed=json.loads((root/'seed_spec.json').read_text())
log=lambda m:(root/'evidence'/(m+'.log')).read_text()
modes=['dev1','dev2','new1','new2']
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
def read(m):
    s=log(m)
    numbers=lambda v:list(map(float,v.split()))
    fields=re.findall(r'group (\d+) \[([^\]]+)\] bias/sd (\S+) (\S+)',s)
    assert len(fields)==12
    rows=[numbers(x[1]) for x in fields]
    pooled,worst=[numbers(z) for z in re.search(r'pooled \[([^\]]+)\] worst \[([^\]]+)\]',s).groups()]
    margin=[numbers(z) for z in re.search(r'margin \[([^\]]+)\] \[([^\]]+)\]',s).groups()]
    fails=numbers(re.search(r'violations \[(.*?)\]',s)[1])
    seconds,reward,memory=s.splitlines()[-3:]
    return dict(rows=rows,pooled=pooled,worst=worst,margin=margin,fails=fails,
                bias=max(float(x[2]) for x in fields),sd=max(float(x[3]) for x in fields),
                time=float(seconds.split()[1]),reward=float(reward),peak=int(memory)/2**20)
for m in modes:
    x=read(m)
    assert x['reward']==1 and x['time']<=120 and x['peak']<3072
    assert all(15<=v<=24 for part in x['margin'] for v in part)
for name in ['dev','new']:
    assert log(name+'1').split('elapsed')[0]==log(name+'2').split('elapsed')[0]
for m in controls:
    assert log(m).splitlines()[-2]=='0.0'
dev,new=read('dev1'),read('new1')
static,strong=map(read,controls[2:])
killed=sum(v>=2 for v in strong['fails'])
assert killed>=4
f=open(root/'A-REPORT.md','w')
def write(*a): print(*a,file=f)
write('''# Round 0 engineering report

## Decision and biomedical scope

Pass the fit gate. The pinned Python source contains the waveform style operator, normalization, two-stage execution, pressure reconstruction and clinical feature evaluation. The CPU build is a patient-calibrated deployment variant of the paper's two outgoing PPG conversions. The paper's full population training experiment is outside scope. No pretrained network, hospital records or external service is used. This test makes no device certification or patient safety claim.

The monitor supplies foot-gated PPG windows at 125 Hz, current beat periods and a synchronized personal calibration library. Each hidden suite has 576 independent subjects, 92,160 paired calibration windows and 46,080 held-out beats. Latent vascular tone and ventricular drive drift and step while cycle length varies. A delayed peripheral main wave, reflection and diastolic component shape PPG. The proximal arterial pulse includes runoff and a dicrotic notch. ECG timing shifts with pulse arrival time and repolarization varies with period. The beat phantom approximates the tail of the previous pulse. It has no patient recordings. Optical corruption includes contact gain, offset and slope, noise, intermittent local motion and partial or total dropout. The two seeds regenerate all subjects, physiological trajectories and corruptions using the same documented task and private stress families.

## Upstream execution and integration

In the editable approximation module the original AdaIN class selects target channels using fixed domain projections over the paired patient dictionary. The same signed coefficients synthesize both domains through the upstream instance normalization and min_max_norm_torch. The refinement module runs the original TwoStageScalingModel.forward, _extract_stage1_output and _unscale_waveform. Stage two receives the decoded arterial shape. Both source regions must change. The worker receives only observations via a fixed-size numerical pipe. The grader checks the fixed runtime hashes and independently reconstructs both outputs from untouched calibration data and both returned heads to 1e-7. The private audit.py compares syntax trees against the five source definitions after stripping docstrings. See PROVENANCE.md for the exact section and file map. In a separate consistency test, the checker accepted a clean reconstruction and rejected an invalid weight sum, a pressure violation, independent ECG and ABP changes, and a nonfinite result (evidence/consistency.log).

The reference learns a within-patient cubic optical response surface in diastolic pressure, pulse pressure and period. Robust iterative joint estimation separates pressure trajectories from gain, offset and drift. A Schur complement and banded solve couple adjacent beats through missing contact. Signed local quadratic interpolation with a bounded coefficient norm transfers that estimate into the two templates. The second head reconciles pressure coordinates with the decoded arterial morphology. No hidden simulator parameters or seeds enter the solution.

## Quantitative gates

All errors are minimized. Headroom is 100 × (limit − measured) / limit, evaluated before display rounding. Worst is the maximum over regime means separately for each axis. Safety and interface conditions are mandatory invariants. Thresholds were frozen using the development suite before testing the independent seed.

|Metric|Pooled limit|Dev|Margin|Independent|Margin|Worst limit|Dev worst|Margin|Independent worst|Margin|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|''')
for i,(name,lim,cap) in enumerate(zip(['ECG MAE','R timing ms','ABP shape MAE','ABP MAE mmHg','SBP MAE mmHg','DBP MAE mmHg'],[.01875,2.51,.00615,1.67,2.19,1.42],[.0212,2.97,.00698,1.96,2.56,1.67])):
    row=[name]
    for j,(key,limit) in enumerate([('pooled',lim),('worst',cap)]):
        row.append(str(limit))
        for x in [dev,new]:
            row.extend([f'{x[key][i]:.8f}',f'{x["margin"][j][i]:.2f}%'])
    write('| '+' | '.join(row)+' |')
write('''
|Hard gate|Development|Independent|
|---|---:|---:|''')
for name,key in [('Largest absolute bias, ≤5 mmHg','bias'),('Largest population SD, ≤8 mmHg','sd')]:
    write(f'|{name}|{dev[key]}|{new[key]}|')
write('''|Regimes passing all pressure safety and performance limits|12/12|12/12|
|Episodes passing finite tensor, coefficient, synthesis and pressure checks|576/576|576/576|
|Both edits and fixed runtime checks|Pass|Pass|

Bias and SD use each of SBP, DBP and derived MAP within each regime. Each beat requires SBP 60–215, DBP 30–125 and pulse pressure 10–100 mmHg. The coefficient sum must equal one within 1e-8, with L1 at most 3.5 plus 1e-8. All returned waveform and pressure tensors are scored without shift or edge exclusions.

## Repeated clean-image runs

|Run|Seed|Reward|Verifier compute seconds|600 s ratio|Cgroup peak MiB|
|---|---:|---:|---:|---:|---:|''')
for m in modes:
    x=read(m)
    write(f'|{m}|{7493 if m.startswith("dev") else 393705627}|{x["reward"]}|{x["time"]}|{600/x["time"]:.1f}×|{x["peak"]:.2f}|')
write('''
Each pair produced identical logged metrics in every regime. Timings span worker launch through exit, including phantom generation and scoring. The resource envelope was 2 CPUs, no GPU, 2900 MiB RAM with swap disabled, no network. Harbor 0.28.0 loaded task.toml with a 600 s verifier timeout. Docker ran the verifier directly. Full runs and control logs are under evidence/. Reproduce after building environment/ with the requested dev tag using ./check new1 new2 dev1 dev2 nop standalone_bypass decoupled_or_static strong_competent_baseline. The independent wrapper imports the same grader and changes only its seed.

## Negative controls

|Private control|Reward|Failure|
|---|---:|---|
|nop|0.0|Untouched starter passes public smoke but fails the required edits|
|standalone_bypass|0.0|Standalone NumPy synthesis with reference inference produces both traces on smoke but leaves the required modules untouched|''')
for m,x in zip(controls[2:],[static,strong]):
    write(f'|{m}|0.0|{sum(x1>lim for x1,lim in zip(x["pooled"],[.01875,2.51,.00615,1.67,2.19,1.42]))}/6 pooled limits missed and {sum(v>=2 for v in x["fails"])}/12 regimes fail at least two axes|')
write('''
The static control uses missing-aware centered correlation with period weighting and a subject median pressure scale. The strong control fits a six-component patient-specific optical subspace with masked robust regression for baseline, tilt, gain and morphology. It uses confidence-weighted temporal smoothing, period-aware nonlinear kernel ridge transfer, adaptive pressure smoothing, bounded signed synthesis and pressure safeguards. Both execute through the same pipeline and complete all regimes.

|Control pooled errors|ECG|R ms|Shape|ABP|SBP|DBP|
|---|---:|---:|---:|---:|---:|---:|''')
for m,x in zip(controls[2:],[static,strong]):
    write('|'+m+'|'+'|'.join(map(str,x['pooled']))+'|')
write('''
|Stress family|Strong ECG|R ms|Shape|ABP|SBP|DBP|Axes over cap|
|---|---:|---:|---:|---:|---:|---:|---:|''')
for name,row,count in zip(['Motion and contact loss','High tone with optical tilt','Weak drive with low SNR','Slow rhythm and strong echoes','Fast rhythm and gaps','High physiological lability','Elevated pressure and drift','Low tone and delayed reflection','Low drive and early reflection','Long period with high drive','Gain volatility and noise','Fast rhythm with divergent tone and drive'],strong['rows'],strong['fails']):
    write('|'+name+'|'+'|'.join(map(str,row))+f'|{int(count)}|')
write('\nThe results establish discrimination against these controls. No independent frontier agent trial was run.')
f.close()
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['Patient-calibrated PPG to ECG and ABP synthesis with shared domain-conditioned waveform coefficients','Beat-wise pressure refinement and physical scaling','Joint temporal inference under sensor drift and dropout'],wrong_controls_failed=4,strong_baseline_failed_regimes=killed)
(root/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
