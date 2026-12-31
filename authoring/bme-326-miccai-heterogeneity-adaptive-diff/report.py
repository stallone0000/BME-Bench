import json, re, ast
from pathlib import Path
a = Path(__file__).resolve().parent
t = a.parents[1]/'tasks'/a.name
spec=json.loads((a/'seed_spec.json').read_text())
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
runs=['dev1','dev2','blind1','blind2']
logs={k:(a/(k+'.txt')).read_text() for k in runs+controls}
def row(k,what):
    return next(line.split()[1:] for line in logs[k].splitlines() if line.startswith(what+' '))
def scalar(k,what):
    return float(row(k,what)[0])
for k in runs+controls:
    assert scalar(k,'reward')==float(k in runs)
    assert scalar(k,'memory_bytes')<=3*2**30
    if k in runs:
        assert scalar(k,'total_ns')<120e9
for x,y in [('dev1','dev2'),('blind1','blind2')]:
    assert logs[x].split('elapsed')[0]==logs[y].split('elapsed')[0]
def failures(k):
    return [ast.literal_eval(line.split('miss ')[1]) for line in logs[k].splitlines() if line.startswith('case ')]
strong=failures(controls[3])
count=sum(len(l)>=2 for l in strong)
assert count>=4 and len(strong)==12
limits=[[.458,.00152,.00190,.077,.0377],[.53,.00180,.00213,.1138,.0434]]
metrics=['Corrected source','T2 MSE','Interface','Lesion MAE','Normal hotspot MAE']
report = """# Role A engineering report

## Scope and critical execution path

This task isolates one conditional inverse problem at an interior point of the paper's paired diffusion process. Its x0 is the ideal T2 image. A noisy observation of a latent intermediate is available, which limits comparisons to full source-only translation. The patient cohort, annotation model, trained U-Net and study performance are outside scope. See PROVENANCE.md for the citation and line mapping.

The fixed calibration uses the actual PET convolutional encoder, body and organ embeddings, FiLM transformation and sigmoid head. The evaluator runs this on every phantom and then calls the original Gaussian-product bridge sampler. The worker independently reconstructs the schedule and scale. It calls the submitted body of Diffusion.correct_source, passes that estimate to MedicalRunner.predict and runs the original compute_pred_x0 on the returned standardized score. Eight upstream components match at syntax-tree level after trailing whitespace normalization in string literals. check_source.py reproduces the comparison and checks LICENSE byte for byte.

The verifier checks syntax trees outside the two allowed method bodies. It replaces those bodies with no-ops in the scoring process before compiling the locked engine. Only measurements, support and calibration inputs cross into the worker. It returns two images in non-pickled arrays. A separate entry point cannot replace the engine. This provides process separation for ordinary submissions, without claiming a security boundary against hostile root code.

The generator varies anatomy across head/neck, thorax, abdomen, pelvis and thighs. Twelve joint protocols vary shading, magnitude noise, PET exposure, resolution and residual shift, lesion size and avidity, and diffusion time. Each has 48 independent 96×96 phantoms. Both focal disease and metabolically active normal tissue occur within a slice. The public check uses one 24×24 fixture. The contract specifies orientation, support, blur and padding, mask definitions, timing, inclusivity and reduction order. There are no sequential decisions or ranking ties.

## Reference

The first stage fits log sensitivity robustly to peripheral tissue, debiases magnitude and shrinks overlapping cosine coefficients in mass-normalized coordinates. The second estimates conditional tissue mixtures using PET uptake, observed MR contrasts and spatial noise variance. It backprojects residuals through the MR point spread function, updates tissue probabilities with spatial coherence, then recovers texture and returns the endpoint residual. Stronger smoothing lowers source error but removes interfaces. Metabolic enhancement competes with specificity on hot normal tissue. No fitted model, downloaded artifact or random optimizer is used.

The eight-slice dependence check in probe.txt changes one input at a time. Replacing the predicted scale with uniform noise in forward sampling at fixed Gaussian draws shifts the intermediate by 0.02947 mean absolute intensity inside the body. For the reverse estimator, withholding the PET image changes lesion estimates by 0.16176 on average, substituting the raw source changes them by 0.03265 and flattening the scale changes them by 0.02320. These differences measure sensitivity only. The organ flags are nearly constant in this phantom family. Only seven development slices lack one of the four classes. Coarse body region and PET drive most of the modulation diversity. The probe toggles one organ channel separately to check its effect.

## Oracle margins

Headroom is 100 × (limit − observed) / limit. The peak is the largest protocol value on each axis, which can occur in different protocols. Seed 326 is the graded development suite. Seed 491731 was reserved for the independent check after fixing the solver and limits. Stress trials change only the seed in a temporary copy of the verifier. Both phantom and bridge noise draws change.

| Gate | Limit | Dev | Margin | Unseen | Margin |
|---|---:|---:|---:|---:|---:|
"""
for j,stat in enumerate(['mean','peak']):
    for i,name in enumerate(metrics):
        lim=limits[j][i]
        report+=f'| {stat} {name} | {lim:g} |'
        for k in ['dev1','blind1']:
            val=row(k,stat)[i]
            margin=100*(1-float(val)/lim)
            assert 15<=margin<=24
            report+=f' {val} | {margin:.2f}% |'
        report+='\n'
report+="""
All four oracle runs passed tensor shape, float32 CPU, finiteness, range, exterior zero tolerance, engine integrity, all 60 individual inequalities and all five pooled inequalities. These discrete checks have no percentage margin. All 12 protocol rows, means and maxima matched across consecutive runs per seed at the verifier's nine significant digits.

## Controls

| Control | Reward | Result |
|---|---:|---|
| nop | 0.0 | Missing first engine implementation |
| standalone_bypass | 0.0 | The extra reconstruction script leaves the first engine stub intact |
| decoupled_or_static | 0.0 | Raw source and fixed Gaussian inverse, all five pooled failures |
| strong_competent_baseline | 0.0 | Source, T2 and interface pooled failures, at least two individual failures in COUNT protocols |

The strong solver fits a quadratic log receive field by robust mixture EM with boundary calibration. It applies range-weighted bilateral filtering, variance-weighted multiscale likelihoods, a PET prior with hot-tissue outlier handling, iterated Potts smoothing, partial-volume blur and residual texture correction. It uses the full API and passes both pooled focal errors. Neither numerical control fails on format. Detailed per-protocol rows are in the named run logs alongside this report.

| Control | Reduction | Source | T2 | Interface | Lesion | Hotspot |
|---|---|---:|---:|---:|---:|---:|
""".replace('COUNT',str(count))
for k in controls[2:]:
    for key in ['mean','peak']:
        report+='| '+k+' | '+key+' | '+' | '.join(row(k,key))+' |\n'
report+="""
## Offline ARM64 measurements

Harbor 0.28.0 parsed the task configuration. The local ARM64 image was built with network disabled using the authorized base. The benchmark runs on CPU, with no GPU slot, driver access or VRAM allocation required. The trial script uses a new network-disabled, automatically removed container with two CPUs, all four thread limits set to two, a 3 GiB memory cap and no extra swap. Timings span test.sh including imports. Memory is the cgroup peak for the whole container.

| Trial | Seconds | Peak MiB | Reward |
|---|---:|---:|---:|
"""
for k in runs+controls:
    report+=f"| {k} | {scalar(k,'total_ns')/1e9:.3f} | {scalar(k,'memory_bytes')/2**20:.2f} | {scalar(k,'reward')} |\n"
report+=f"""
The 600 s timeout is {600e9/max(scalar(k,'total_ns') for k in runs):.2f} times the slowest complete oracle verification. The private build, run and trial scripts reproduce these tests. The public handoff lists all starter hashes. There is no measured frontier-agent trial here. Control failures establish discrimination against those implementations only.
"""
(a/'A-REPORT.md').write_text(report)
status=dict(status='ready_for_b',task_id=a.name,subdomain=spec['subdomain'],stack=spec['stack'],gpu_required=False,repo_url=spec['repo_url'],commit_sha=spec['head_sha'],real_system_mechanisms=['PET and region conditioned spatial noise modulation','paired Gaussian diffusion bridge and standardized reverse prediction','MR receive field and magnitude correction','partial volume T2 estimation with physiologic uptake confounding'],wrong_controls_failed=4,strong_baseline_failed_regimes=count)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
