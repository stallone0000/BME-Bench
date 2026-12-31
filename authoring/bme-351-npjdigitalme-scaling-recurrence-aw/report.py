from pathlib import Path
import ast, json, re
root=Path(__file__).parent.resolve()
task=root.parents[1]/'tasks'/root.name
doc=(task/'environment/CONTRACT.md').read_text()
names,pooled,local=zip(*(line.strip('|').strip().split(' | ') for line in doc.splitlines() if re.match(r'^\| \w+ \| 0\.',line)))
pooled,local=list(map(float,pooled)),list(map(float,local))
assert len(names)==5
def load(name):
    return (root/(name+'.log')).read_text()
def stats(run):
    s=load(run)
    return tuple(map(ast.literal_eval,re.search('POOLED (.*) MAX (.*)',s).groups()))
def bysite(run):
    return [ast.literal_eval(s.split(' ',1)[1]) for s in load(run).splitlines() if re.match(r'^\d+ \[',s)]
def secs(run):
    return float(re.search('elapsed (.*)',load(run)).group(1))
runs=['dev1','dev2','fresh1','fresh2']
for r in runs:
    assert 'reward 1' in load(r) and len(bysite(r))==12
for x,y in zip(runs[::2],runs[1::2]):
    assert bysite(x)==bysite(y)
report = ['''# Round 0 engineering report

## Scope and integration

The T11_BHI task reconstructs adjudicated longitudinal problem lists from incomplete external records. The temporal model in the paper needs a history that distinguishes first documentation from later repetitions. A false early code changes the entire sequence of supervision and the history used to query future complication scores. A delayed code has the opposite effect. The same six weighted joint histories must meet all five objectives. The recurrence operator and visit model are applied to those histories inside the verifier. This is a controlled measurement of input integrity and score fidelity. It cannot validate clinical utility or the performance of a foundation model on real patients.

The source mapping and training trace are in PROVENANCE.md. The two required methods live in the adapted dataset and GPT classes. The fixed runner calls both in a subprocess. The scorer separately imports the original build-time copies from /opt/clinical. It recomputes first-event distributions and positive supervision with the upstream count operator. It evaluates every distinct history per patient with the visit mask, day rotations, Transformer, tied readout and summed-logit pooling. No logits, labels or metrics supplied by a participant are trusted. The operator probe in operators.py confirmed the recurrence floor, unit negative weights and equivalence of isolated and batched horizon queries. A chart change moved a pooled score by 0.04897 and changing the query horizon moved one by 0.03526 in that probe. See operator.log.

This CPU deployment uses a 6,816-parameter decoder fit on a separate deterministic synthetic stream. No hospital data or external weights are used. The GPU hint in the seed was unnecessary at this scale. The configured 4,096 MB Harbor limit coexists with a stricter 3 GiB cgroup during manual validation. Harbor's Task parser accepted the configuration. Validation used direct offline ARM64 Docker runs, two CPUs and the four thread limits in check.sh. No real frontier-agent trial was conducted.

## Inference and stress design

The hidden suite contains 61,440 patients, 552,960 follow-ups and 12 site regimes. Sites vary in transient stress mix and duration, admission phase, coding carry-forward, assay precision, panel outages, calibration drift and channel loss. Each patient's analyzer changes lot over calendar time. Damaged standards, cross-channel interference, correlated acute mimics and unreliable chart codes obscure the persistent flags. All random variation is seeded. The problem-list and instrument models are stylized biomedical phantoms.

The reference calibrates each output from matched standards by robust regression. It jointly smooths eight chronic combinations and four shared acute states using elapsed time, the previous observed claim and a contamination likelihood. Six staggered probability grids preserve different parts of each onset distribution. A constrained, regularized moment fit adjusts the weights jointly for cumulative and first-event fidelity, clipping and renormalizing if necessary. No stochastic training occurs at evaluation time.

Initial tests exposed narrow margins on a second calibration cohort. The final design distributes the laboratory lots across eight analyzers per interval and improves the scenario weights. Seed 90324167 was used for calibration. The final fresh seed 741328099 was reserved until after this change. It replaces the patient histories, transfer matrices, assay data, coding, stress paths and nuisance draws under the same twelve deployment profiles.

## Dual locks

Headroom is 100 × (limit − error) / limit. Worst is the largest site error on that axis, so it can refer to different sites. The margin test is applied to pooled errors and binding worst-site errors. Per-site results are in the matching log files.

| Lock | Axis | Limit | Development | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|''']
margins=[]
for j,(label,limits) in enumerate(zip(['Pooled','Worst'],[pooled,local])):
    for i,(name,lim) in enumerate(zip(names,limits)):
        row=f'| {label} | {name} | {lim:g} |'
        for r in runs[::2]:
            x=stats(r)[j][i]
            m=100*(1-x/lim)
            margins.append(m)
            row+=f' {x:.9g} | {m:.2f}% |'
        report.append(row)
print('Margins',margins)
report.append('''
Every reference run passed all 12 sites and all schema and chronology invariants. The two repeats in each suite had identical full-precision site metrics. The discrete requirements are exact gates with no numerical slack other than the stated mass tolerance.

| Run | Seconds inside evaluation | Peak GiB for container | Timeout multiple | Reward |
|---|---:|---:|---:|---:|''')
for r in runs:
    sec=secs(r)
    peak=int(load(r).strip().splitlines()[-1])/2**30
    assert peak<=3 and sec<=120
    report.append(f'| {r} | {sec:.2f} | {peak:.3f} | {600/sec:.1f}× | 1.0 |')
report.append('''
## Mechanical controls

The unmodified starter and a separate first-claim program both stop at the required unimplemented method. The static control wires that same estimate into both methods. The strong control uses all calibration pairs, robust channel fits, patient-specific hazard, gap-dependent four-profile persistence, carried billing history, missingness, outlier likelihood and the same six-history weight optimization. Its three eight-state smoothers each use the corresponding assay and the stress readout, marginalizing other chronic contributions to interference by prior moments. This loses the ability to resolve a shared stress from the concurrent evidence across all three conditions. The joint median control uses the full joint smoother but commits to a single absolute-error optimal date per condition. No control uses outcomes.

| Control | Late | Early | Dating | Repeat | Score | Pooled axes failed | Sites failing ≥2 axes | Reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|''')
for ctrl in ['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','joint_median']:
    assert '\n0.0\n' in load(ctrl)
    if ctrl in ('nop','standalone_bypass'):
        assert 'NotImplementedError' in load(ctrl)
        report.append(f'| {ctrl} | — | — | — | — | — | interface | — | 0.0 |')
        continue
    errors=stats(ctrl)[0]
    bad=sum(x>l for x,l in zip(errors,pooled))
    failures=[sum(x>l for x,l in zip(row,local)) for row in bysite(ctrl)]
    count=sum(f>=2 for f in failures)
    if ctrl=='strong_competent_baseline':
        assert bad>=2 and count>=4
        strong=count
        strongfail=failures
    report.append('| '+ctrl+' | '+' | '.join(f'{x:.9g}' for x in errors)+f' | {bad} | {count} | 0.0 |')
report.extend(['',f'Strong control site failures in site order, as number of axes above the local ceiling, were {strongfail}. The per-run logs retain unrounded values.','', 'The agent-facing freeze is recorded in PUBLIC-HANDOFF.md. The original MIT collective copyright is retained. No named author, paper citation or private infrastructure identifier appears in the task.'])
(root/'A-REPORT.md').write_text('\n'.join(report)+'\n')
assert min(margins)>=15 and max(margins)<=24
s=json.loads((root/'seed_spec.json').read_text())
status={k:s[k] for k in ['task_id','subdomain','stack','repo_url']}
status.update(status='ready_for_b',gpu_required=False,commit_sha=s['head_sha'],real_system_mechanisms=['longitudinal record reconciliation under assay drift and coding carry-forward','positive recurrence-weighted multi-label visit supervision','visit-causal temporal attention with two future separator queries','condition code-set logit pooling'],wrong_controls_failed=5,strong_baseline_failed_regimes=strong)
(root/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
