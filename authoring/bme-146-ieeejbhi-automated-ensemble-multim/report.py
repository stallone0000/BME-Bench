"""Build the private evidence tables from the raw Docker logs."""
from pathlib import Path
import re
import json

a=Path(__file__).resolve().parent
runs=a/'runs'
s=json.loads((a/'seed_spec.json').read_text())
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
samples=['oracle1','oracle2','fresh1','fresh2']
logs={k:(runs/(k+'.log')).read_text() for k in controls+samples}

def field(k,regex):
    return re.search(regex,logs[k])[1]
def meter(k):
    return (int(field(k,r'verifier_ns (\d+)'))/1e9,int(field(k,r'peak_bytes (\d+)')))
def summary(k,axis):
    return list(map(float,field(k,axis+r' \[([^\]]+)\]').split()))
def digest(k):
    return field(k,r'scores sha256 (\w+)')

assert all('reward 1.0' in logs[k] for k in samples)
assert all('reward 0.0' in logs[k] for k in controls)
assert 'failed axes [12 12 12 12] regimes with >=2 failures 12' in logs[controls[-1]]
assert digest('oracle1')==digest('oracle2') and digest('fresh1')==digest('fresh2')
assert all(meter(k)[0] <= 120 and meter(k)[1] < 3*1024**3 for k in logs)
lines=['''# Round 0 engineering report

## Scope and fit

The patient-level review objective is a new engineering extension of the paper's weighted multimodal inference and interpretation system. No model accuracy contest, downloaded weights or hospital data. The benchmark evaluates whether a 19-entry review retains behavior across 256 jointly perturbed image and chart observations. One suite exercises 36,864 paired examinations, plus separate adjudication data for the five-way calibration. Source history, limitations and page mapping are in PROVENANCE.md.

The environment preserves the upstream feature classifier, joint forward pass, probability averaging, and explanation adapters. The two cameras supply fixed optical-density projections to these actual 32-unit heads. The grader constructs a separate reference instrument per regime, using a deterministic regularized linear readout on synthetic class-dependent phantoms, and reloads it into the worker. The model and panel implementations and fixed orchestration are SHA-256 checked. Both the verifier and the worker execute these heads. The submitted solution must complete the calibration, explanation and panel-reduction functions imported by that orchestration. The reference also checks attribution conservation using the native wrapper forward calls.

Each lesion uses irregular borders, pigment variation, vascular and surface contrast, RGB reflectance, directional shading, sensor noise and quantization. The 12 rows of tests/phantom.py STRESS combine reference capture, defocus, chromatic drift, heavy hair, high glare, off-centering, low contrast with blur, high pigmentation with reporting uncertainty, glare with missing chart indicators, occlusion with defocus, bright illumination with glare, and combined motion and chart stress. Within each regime acquisition settings vary across observations. Age, site and tissue remain patient-specific while symptom entries vary between reports or become unknown. This is a synthetic model audit. No evidence of real-world diagnostic validity follows.

## Oracle and independent checks

The reference solves simplex calibration with analytic derivatives, propagates 14 directional components across camera activation intervals, then integrates each second-layer active duration. The verifier uses a separate reverse accumulation with endpoint signs, pixel-level backprojection, full-batch logit conservation and independent probability recomputation. The four metrics share one nonnegative sparse measure. A change that makes the risk curve more accurate can lose signed chart or spatial information. The search uses fully refitted exchanges, a visited-support set, restarts from elite supports and block reweighting for competing residuals. No labels from the review cohort, seeds from the generator or per-regime answers enter the solution.

The contract pins coordinate order, skin reference, chart encoding, logits versus probabilities, simultaneous zero baseline, gate boundaries, signed aggregation, population normalization, ties, cutoff inclusion, support counting, regime sizes and noncausal batch semantics. There is no timing-based quality metric. Fixed CPU thread counts and deterministic random streams are used. The scorer and submitted code run in separate processes with array-only exchange. This is integrity checking inside Harbor's shared root container. It provides no root-level security isolation.

## Fidelity measurements

Headroom is 100 × (limit − observed) / limit, computed here from the eight-decimal log values. Worst means the maximum of that axis over the twelve regime RMS values. Each individual regime is subject to the same ceiling.

| Axis | Lock | Limit | Development | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|''']
for kind,caps in [('pooled',[.000328,.000330,.000330,.000335]),('worst',[.000395]*4)]:
    for name,cap,d,f in zip(['Diagnosis','Risk','Spatial','Chart'],caps,summary('oracle1',kind),summary('fresh1',kind)):
        md,mf=(1-d/cap)*100,(1-f/cap)*100
        assert 15<=md<=24 and 15<=mf<=24
        lines.append(f'| {name} | {kind} | {cap:.6f} | {d:.8f} | {md:.2f}% | {f:.8f} | {mf:.2f}% |')
lines += ['''
The following are hard pass/fail invariants. Percentage tuning does not apply to numerical correctness or discrete checks.

| Check | Required | Both repeats of each suite |
|---|---|---|
| Fixed sources and finite binary64 shapes | All | Pass |
| Nonnegative masses and calibration weights | Sum within 1e-10, at most 19 positive review entries | Pass |
| Calibration gap | ≤ 1e-7 | Pass |
| Probability agreement | ≤ 1e-9 | Pass |
| Signed explanation and conservation | Each ≤ 2e-7 | Pass |
| Regime gates | 48/48 per run | Pass |

## Controls

All four controls are in a-controls/. Exact raw verifier output including per-regime arrays is in runs/. Calibration rejection precedes fidelity scoring. The standalone control exercises the full numerical solution on the smoke input outside the imported entry points, leaving the starter modules unchanged. The static control uses the oracle calibration and attributions but clusters only diagnostic and risk features by weighted medoids. The strong control uses the same full calibration and exact attribution as the oracle, all 25 normalized coordinates, 32 fully refitted greedy starts (one deterministic and 31 randomized), rank-one exchange scoring with positivity screening, up to 60 improvement rounds per start, then block balancing on its best support. Its failure is quantitative after passing all hard checks.

| Control | Reward | Diagnosis | Risk | Spatial | Chart | Regimes failing at least two axes |
|---|---:|---:|---:|---:|---:|---:|''']
for k in controls:
    if 'ValueError: calibration' in logs[k]:
        lines.append(f'| {k} | 0.0 | calibration rejected | — | — | — | unscored |')
    else:
        scores=' | '.join(f'{v:.8f}' for v in summary(k,'pooled'))
        lines.append(f'| {k} | 0.0 | {scores} | 12/12 |')
lines += ['','## Repetition and resources','',
          'Development seed 71015619. The independent 48-bit seed '+(runs/'fresh.seed').read_text().strip()+' was drawn after choosing limits, before inspecting fresh results. The private runner changes only the generator seed and path to the copied verifier. The two score hashes in each pair cover every binary64 lesion score, excluding elapsed times.','',
          '| Run | Reward | Verifier seconds | Container peak bytes | Score SHA-256 |',
          '|---|---:|---:|---:|---|']
for k in samples+controls:
    sec,b=meter(k)
    lines.append(f'| {k} | {field(k,r"reward ([0-9.]+)")} | {sec:.3f} | {b} | '+(digest(k) if 'scores sha256' in logs[k] else 'early rejection')+' |')
slow=max(meter(k)[0] for k in samples)
lines += ['',f'The slowest oracle verification was {slow:.3f} s, giving {600/slow:.1f}× headroom against Harbor and {580/slow:.1f}× against the inner timeout. Peak includes imports, worker and generation via cgroup memory.peak. No GPU requested or used.','',
'Built the environment on native ARM64 as bmebench-a-'+s['task_id']+':dev. Scripts run and check use disposable offline Docker containers, two cores, 3 GiB memory including swap limit, read-only verifier, controls and solution mounts. Rebuild that tag and invoke ./check with oracle, fresh or a control name from this directory to reproduce. The schema and entry points were tested directly with Docker. No live frontier trial is claimed.']
(a/'A-REPORT.md').write_text('\n'.join(lines)+'\n')
