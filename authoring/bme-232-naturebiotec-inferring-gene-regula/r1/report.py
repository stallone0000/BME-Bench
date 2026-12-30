from validate import *

def fmt(values):
    return ' | '.join('%.6f'%x for x in values)
def margin(name):
    return [100*(1-x/y) for x,y in zip(losses(load(name)),caps)]
def row(name):
    d=load(name)
    times=d['elapsed_sec']
    rss=d['cases'][-1]['metrics']['peak_rss_mib']
    return f'| {name} | {d["reward"]} | {d["counts"]["pass"]}/49 | {times:.3f} | {600/times:.2f}× | {rss:.2f} | {min(margin(name)):.3f}–{max(margin(name)):.3f}% |'
dev=losses(load('dev-1'))
other=losses(load('holdout-1'))
runs=['dev-1','dev-2','holdout-1','holdout-2']
controls=['r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop','moment_drift','marginal_map']
def breakdown(name):
    d=load(name)
    mistakes=[sum(x<0 for x in margin(name)[i:i+5]) for i in range(0,25,5)]
    pooled=fmt(losses(d)[-5:]) if losses(d) else '— | — | — | — | —'
    return f'| {name} | {d["reward"]} | {d["counts"]["pass"]}/{d["counts"]["total"]} | {d["elapsed_sec"]:.2f} | '+(' / '.join(map(str,mistakes)) if losses(d) else 'entry points')+' | '+pooled+' |'
report="""# Role A · Round 1 · Causal two-context atlas transfer

## Scope and upstream lineage

Read the full prior B report before editing. Verified the pinned local upstream checkout and audited its Net, EWC, motif graph and binding code. See PROVENANCE.md for source paths, version and paper mapping. The task remains one synthetic single-target multiome inverse problem. No clinical or experimental validation is claimed. There are no external model or data downloads.

The public first-layer transfer, calibrated diagonal and graph penalty, cosine kernel and strength reduction are retained. Queries still require signed uniform-order marginal allocations with both nonlinear layers active. One transfer determines all five readouts. The kernel and marginal checks are independent of estimator internals. Each stream contains two atlas-derived context networks. Conditional accessibility with calibrated residuals provides pairing evidence in addition to the registration process. Two serial stages conserve the context fractions. Only the target channel mixes their responses, on matched input profiles. A registration change reinitializes instrument polarity while the same lane can carry its offset forward. Triplet noise has full covariance and shared damage. This measurement model is a benchmark addition.

## Irreversible stream and scoring

Each of four regimes contains 896 independent targets, each with six alternating releases. The generator yields one packet, then the worker validates and copies the estimate, checks the adjusted network's four explanations and accumulates error before resuming the generator. Each stream has a separate mutable dictionary. Interleaved replay checks reproducibility. Hard checks also cover immutable prefixes, upstream behavior, isolated allocation calls, edge cases, allocation accuracy, feasibility, input integrity and peak RSS. Late errors have greater weight. Each normalized RMS loss has its own regime ceiling and a stricter pooled constraint than the mean of the four ceilings.

| Regime | Distinguishing factors |
|---|---|
| 1 | Sticky lanes, short releases, moderate residence and correlated noise |
| 2 | Cyclic drift, long residence, dense antagonistic motifs, heterogeneous covariance and frequent damage |
| 3 | Sparse transitions, isolated nodes, correlated RNA and high accessibility dropout |
| 4 | Nonstationary registration, block motifs, larger polarity shifts and stronger gating |

The two programs can jointly have 5,280² candidate pairs before accounting for 12 registration and polarity states. The reference uses a pruned discrete filter, reuses fixed hidden activations and integrates over damage. It introduces the second context at its first possible contribution, retains a bounded set of pairs and returns the incoming marginal mean. This is approximate. On small unpruned Cartesian checks with scalar network calls, 24 causal means agreed within 1.09e−10 (a-controls/independent_check.py and r1/dense-check). Exact subset allocations are calculated separately. The verifier compares their signed values to a float64 reference.

## Winner provenance and controls

The trajectory for trial bme-232-naturebiotec-inferring-g__Y2fnqY5 contains three source edits. Replayed against archived stubs, these recovered both modules including the nonlinear posterior quadrature and projected optimization. Their hashes and edit script are in a-controls/r0_winner. The archived verifier rerun scored 96/96 with the same per-case records as Harbor except peak RSS. Neither module needed a compatibility adapter. Every scored release retained the signed allocation audit.
 
Numbers of failed ceilings appear in regime order followed by pooled. The last five columns show pooled losses.

| Control | Reward | Checks passed | Seconds | Failed ceilings | Transfer | Binding | TF | RE | Expression |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
"""+'\n'.join(map(breakdown,controls))+"""

* The winner integrates each release in isolation. It cannot disambiguate the two contexts or remove the polarity offset under this measurement law.
* The strong two-release baseline carries the exact mixture fractions and propagates the unconditional boundary registration distribution. It recomputes a joint posterior on the last two releases with fresh transfer priors and the full nonlinear observation law, polarity, pairing, damage and attribution calculations. When both programs first enter together it uses the leading 119 prior hypotheses per context for large panels.
* The decoupled estimator retains the streaming filter but assumes instantaneous channel replacement.
* The standalone implementation installs a complete estimator behind predict.py only. The private standalone-smoke run checked its estimates and allocations on six releases. The prescribed imports still resolve to stubs. Nop leaves both modules untouched.
* The additional moment_drift ablation approximates signed drift by a rank-one Gaussian covariance contribution. It fails three regimes and every pooled ceiling. The two-release baseline above is the required strong control.
* The marginal MAP control has the same streaming inference as the reference. It returns the most probable signed support. All five pooled scores pass, but regime 2 TF edges score 0.428190 against 0.415. This isolates the contribution of the per-regime constraint.

## Calibration and untouched validation

The full-size calibration runs used 913017 and 238107. Initial limits used the mean losses divided by 0.80 per regime and 0.815 pooled, rounded to three decimals. Seed 2118223833 passed but had only 11.80% margin on regime 2 RE. Counted it as calibration and revised only that ceiling from 0.423 to 0.442. The sample generator, readouts, reference and all other limits stayed fixed. Initial reports are retained separately. After freezing the final files in r1/frozen.sha256, drew validation seed 1216403251. Only the worker seed changes. The paired runs for each seed have identical 25-element loss vectors. Headroom is 100 × (1 − loss/cap).

| Run | Reward | Checks | Worker seconds | 600 s ratio | Peak MiB | Margin range |
|---|---:|---:|---:|---:|---:|---:|
"""+'\n'.join(map(row,runs))+"""

| Scope | Axis | Ceiling | Dev | Margin | Validation | Margin |
|---|---|---:|---:|---:|---:|---:|
"""
for i,(cap,x,y) in enumerate(zip(caps,dev,other)):
    scope=['R1','R2','R3','R4','Pooled'][i//5]
    axis=['Transfer','Binding','TF','RE','Expression'][i%5]
    report+=f'| {scope} | {axis} | {cap:.3f} | {x:.6f} | {100*(1-x/cap):.3f}% | {y:.6f} | {100*(1-y/cap):.3f}% |\n'
report+="""
## Reproduction and handoff

The private run launcher uses the specified Round 1 image, automatic removal, cleanup trap, 2 CPUs, four thread caps at 2, no network and a 4 GiB container limit. PyTorch uses one worker thread internally. The worker RSS guard is 3072 MiB. The runtime ratio uses measured verifier seconds including all 21,504 scored calls. Docker build and startup are outside that measurement. The only public check is a shape and finiteness smoke test. Harbor 0.28.0 loaded the task configuration. Role A ran the worker directly inside Docker. No Round 1 Harbor solver gate has been run.

From the benchmark root, rebuild the tagged image from the task environment. The private launcher r1/repeat runs the installed solution on both seeds. Use r1/check with control names to replay controls. The results, console and reward files live in r1/<run>. The script r1/validate.py checks frozen hashes, contract table equality, the archived winner replay, full-precision margins and deterministic reruns. The public file digest and anonymity scan are in PUBLIC-HANDOFF.md. Prior B and C reports refer to Round 0.
"""
(a/'A-REPORT.md').write_text(report)
status=json.loads((a/'r0/A-STATUS.json').read_text())
status.update(round=1,status='ready_for_b',wrong_controls_failed=len(controls),strong_baseline_failed_regimes=4,
    real_system_mechanisms=['causal alternating multiome atlas transfer','serial target-channel carryover','joint registration, polarity and damage','graph and Fisher retention','binding, signed TF and RE edges and held-out expression'],
    dev_seed=913017,validation_seed=int(seed),regimes=4,streams_per_regime=896,committed_releases=21504,
    oracle_rewards={n:load(n)['reward'] for n in runs},control_rewards={n:load(n)['reward'] for n in controls},
    min_headroom_pct=min(margin('dev-1')+margin('holdout-1')),max_headroom_pct=max(margin('dev-1')+margin('holdout-1')),
    min_runtime_ratio=600/max(load(n)['elapsed_sec'] for n in runs),deterministic=True)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
