from summarize import *
import json
import hashlib
import tomllib
import re

dev,fresh = load('verified1'),load('blind1')
checks = [load(k) for k in ("verified1","verified2","blind1","blind2")]
assert [i[6] for i in checks] == [1.]*4
for first,second in zip(checks[::2],checks[1::2]):
    assert first[:4] == second[:4] and first[7] == second[7]
    for values,limits in zip(first[:2],caps):
        assert all(.15 <= 1-v/c <= .24 for v,c in zip(values,limits))
assert max(i[4] for i in checks) <= 120 and max(i[5] for i in checks) < 3*2**30
wrong = [load(n) for n in names]
assert all(x[6]==0 for x in wrong)
def failures(values,thresholds):
    return sum(x>y for x,y in zip(values,thresholds))

multi = sum(failures(row,caps[1])>=2 for row in wrong[-1][7])
assert multi>=4 and failures(wrong[-1][0],caps[0])>=2
seed = json.loads(Path('seed_spec.json').read_text())
assert tomllib.loads((task/'task.toml').read_text())['environment']['gpus']==0

doc = ['''# Role A verification

## Scope and critical path

Passed the fit gate. This is the signal reconstruction branch of the five-lead system. No clinical performance claim is made. The source map and version differences are in PROVENANCE.md. The reconstruction target is the clean signal underlying the observed regions of complementary masks. The two banks have different interference even on the same epoch. The inverse problem requires preserving clinically interesting transients amid pickup of similar spectral content.

The generator runs the upstream channel mask routine conditioned on both views seeing every channel at least twice. One shared encoder unfolds each 30 s input into ten patches. Its editable bottleneck emits five compressed coefficient streams. The parent process keeps clean labels and masks in memory, the prediction process receives observations, and the parent applies the two-axis upstream decoder patch by patch before remasking and fusion. The parent scores channel reconstruction with loss_recon_val and sim_loss and measures distortion of the upstream loss_cont per-negative hinges. The encoder prefix, decoder, mask, loss functions and package initializer have integrity checks. The worker has no standalone prediction interface. Only the editable encode path is changed by the solution. The projection smoke and solved smoke both returned Interface OK. A separate parity check in a-controls/parity.py verified complementary support, the mean of the exposed hinges against the upstream scalar reduction, and decoder order against direct patch synthesis.

The original neural blocks are present for experimentation but unnecessary for this inverse problem. The task replaces training with fixed decoder weights and a deterministic estimator. No proprietary corpus, checkpoint or GPU is needed. The reference uses channel-dependent spectral weighting and alternates a joint signed rank-one impulse-response fit in the individual noise metrics with a shared time-varying gain estimate. The latter uses whitened residuals, pooling across currently connected leads and a banded curvature-penalty solve across the epoch. The fitted pickup is removed before projection. Excessively flexible cancellation erases real muscle and cortical detail. Insufficient tracking leaves false flow energy during suppression and perturbs the time alignment loss.

An initial version with independent transfer paths was too easy. The full adaptive channelwise solver passed, with pooled errors 0.01051576, 0.05913952, 0.00340365, 0.09580879 and 0.08285177. The old run is retained under round0/. The final task models common-mode pickup through one bank response with signed lead gains, making shared system identification consequential. The oracle takes advantage of the common response. The earlier baseline was preserved unchanged and a second joint baseline added. A pilot with 96 epochs per regime had unstable worst contrast margins, so I increased coverage to 144. Local source comparisons confirmed that generate_masks, sim_loss, loss_recon_val and both decoder forward methods retain their upstream syntax trees apart from the standalone mask function decorator.

## Physical coverage

Each suite has 12 regimes of 144 independent epochs with fresh masks, paths, modulation, spectral content, event timing and monitor waveforms. The zero-based profiles in tests/phantom.py span waking with mild interference, light sleep with partial attenuation, spindle-rich sleep with suppressed flow and arousal, slow-wave sleep with colored noise, rapid eye activity with deep attenuation, narrowband pickup with low chin tone, slow sleep with fast modulation and suppressed flow, strong arousal with contact shift, waking with fast gain changes, light sleep with attenuated flow, high sensor noise with intermittent flow, and eye activity with partial attenuation. Epoch generation is independent within each regime. I calibrated on development seed 63190531 and pilot seeds 858301041 and 303819441. Both pilot draws passed with the smaller suite but had only 14.29% and 11.25% worst contrast headroom respectively at the limits then in effect. I increased sample size and allowed for this variation in setting the final contrast ceiling. After increasing to 144, a verification draw with seed 760401359 passed but had marginal worst headroom on chin (14.80%) and contrast (25.55%). It was folded into calibration and those two limits alone were adjusted to 0.00915 and 0.0424. The final holdout seed 912503819 was evaluated only after freezing the new contract. No final holdout tuning.

## Oracle results

Headroom is 100 × (limit − error) / limit. Worst means the largest of the 12 regime errors independently on each axis. Values shown to eight decimal places are for reporting only.

| Lock | Neural | Chin | Flow | Shape | Contrast |
|---|---:|---:|---:|---:|---:|''']
for i,lock in enumerate(['pool','worst']):
    doc.append(f'| {lock} limit | {fmt(caps[i])} |')
    for name,data in [('dev',dev),('fresh',fresh)]:
        doc.append(f'| {name} {lock} | {fmt(data[i])} |')
        doc.append(f'| {name} {lock} headroom | {margins(data[i],caps[i])} |')
doc.append('''
| Run | Reward | Flow inversions / pairs | Seconds in grader | Peak bytes | Timeout multiple |
|---|---:|---:|---:|---:|---:|''')
for key,(_,_,bad,total,t,m,r,_) in zip(['dev1','dev2','fresh1','fresh2'], checks):
    doc.append(f'| {key} | {r} | {bad} / {total} | {t:.3f} | {m} | {600/t:.2f}× |')
doc.append('''
All four runs passed the finite tensor, shape, type, immutable file and zero-inversion requirements. Those are exact gates without percentage slack. Repeated runs matched on all reported regime values, pooled values, maxima and inversion counts. Time is elapsed time in main including synthesis, worker startup, inference and scoring, excluding initial grader imports. Peak is cgroup memory.peak. No GPU was exposed.

## Controls

All five ran through the same test.sh on the development seed. Each log ends with the numeric reward read from the verifier file.

| Control | Neural | Chin | Flow | Shape | Contrast | Pooled misses | Regimes failing ≥2 axes | Flow reversals | Reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|''')
for name,(mean,worst,bad,total,t,m,r,rows) in zip(names, wrong):
    doc.append(f'| {name} | {fmt(mean)} | {failures(mean,caps[0])} | {sum(failures(row,caps[1])>=2 for row in rows)} | {bad} | {r} |')
doc.append('''
The untouched starter simply projects the contaminated patch. The bypass installs a separate lagged least-squares and Wiener filter without changing the shared model, so its scored output equals the starter. The static control estimates a full signed twelve-tap path from observed samples on each lead and bank using ridge regression. The joint_svd control uses those lags, the reference spectral weights, six iterations of gain estimation with the same banded smoother, and a common path estimated via confidence-weighted SVD of normalized channel ridge fits with re-estimated signed gains. The strong_competent_baseline control knows the correct tap support and uses the reference spectral priors. It alternates generalized ridge regression with a smooth nonstationary gain per channel for six iterations, solving regularized banded systems through gaps. It handles the actual codec, masks and all scoring requirements. Its channel-specific gains have less evidence when the observed lead has little usable bandwidth.

The adaptive channelwise solver violated at least three local ceilings in each of the twelve regimes. The extra joint SVD solver cleared the individual regime ceilings but failed four pooled axes. Its neural error in particular is close to the pooled cap. The results establish discrimination against the tested methods, not a guarantee against all possible agents.

| Strong control regime | Neural | Chin | Flow | Shape | Contrast | Misses |
|---|---:|---:|---:|---:|---:|---:|''')
for i,row in enumerate(wrong[-1][7]):
    doc.append(f'| {i} | {fmt(row)} | {failures(row,caps[1])} |')
doc.append('''
## Reproduction and audit

The private run helper builds the authorized development tag and runs CPU containers with removal, no network, a 3 GiB limit, two CPUs and all four thread variables set to 2. From this directory use ./run build, ./verify dev verified1, ./verify dev verified2, ./verify fresh blind1, ./verify fresh blind2, then ./verify with each control name. The fresh helper substitutes only the generator seed in a temporary grader. The repeat check and these tables are generated by report.py. The verified and blind oracle logs and named control logs preserve all per-regime scores.

The public contract specifies bank order, tensor rows, sample and patch indexing, lag signs, epoch edges, flow ties, masked reductions, distances, thresholds and offline access. It contains no solution procedure. Only a one-epoch schema smoke is included. The handoff manifest lists public hashes. The verification here is direct Docker execution, without an independent blind agent trial.''')
Path('A-REPORT.md').write_text('\n'.join(doc)+'\n')
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['Complementary five-lead PSG patch acquisition','Changing multipath interference from monitored acquisition banks','Compressed patch reconstruction with paired temporal contrast','Airflow suppression preservation'],wrong_controls_failed=len(names),strong_baseline_failed_regimes=multi)
Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
