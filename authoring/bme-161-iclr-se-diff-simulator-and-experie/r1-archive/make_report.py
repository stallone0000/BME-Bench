"""Rebuild the private summary only from passing, frozen verification receipts."""
from check_results import *
check()

def seconds(n):
    return int(re.search(r'elapsed_ns (\d+)',(root/n/'run.log').read_text())[1])/1e9

def row(n):
    d=read(n)
    fail=sum(not c['passed'] and c['id'].endswith('_quantitative_sla') for c in d['cases'])
    counts=d['counts']
    m=d['pooled_metrics']
    vals=' | '.join(f'{x:.4f}' for x in m.values()) if m else ' | '.join(['—']*6)
    return f"| {n} | {d['reward']:.1f} | {counts['pass']}/{counts['total']} | {fail} | {vals} | {seconds(n):.2f} | {d['combined_peak_rss_mib']:.1f} |"

def detail(n,k,m):
    d=read(n)
    lim=d['pooled_limits'] if k=='pooled' else d['regime_limits'][k]
    return '| '+n+' | '+k+' | '+' | '.join(f'{v:.5f} ({100*(1-v/lim[label]):.2f}%)' for label,v in m.items())+' |'

matrix='\n'.join(row(n) for n in oracles+negative)
cells=[]
margins=[]
for n in ('dev1','fresh1'):
    d=read(n)
    for k,r in dict(pooled=d['pooled_metrics'],**d['regime_metrics']).items():
        cells.append(detail(n,k,r))
        lim=d['pooled_limits'] if k=='pooled' else d['regime_limits'][k]
        margins.extend(100*(1-v/lim[label]) for label,v in r.items())
slow=max(map(seconds,oracles))
memory=max(read(n)['combined_peak_rss_mib'] for n in oracles)
summary=f"""# Role A verification for Round 1

## Scope

The task remains one paced ECG prior calibration and latent denoising workflow in T01_BSP. It runs entirely on ARM64 CPU in the neuro-signal environment. The frozen upstream revision and paper correspondence are in PROVENANCE.md. I reviewed the complete previous B-REPORT.md and retained the independent tensor calculations and the six immutable modules. The production path still computes the diffusion clean latent, executes MiniDecoderMSE, permutes the decoded tensor and evaluates dynamics, six frontal identities and all 16 spectral pairs. The same submitted simulator parameters generate every training target and clean held-out voltage. These are synthetic bench measurements, with no clinical performance claim.

## Why the previous solution fails

The winner recovered jitter, landmark geometry, endpoint drives, AR innovations and persistent offset steps by an offline per-panel fit. It used two initializations and guarded the query voltage. Even a perfect fit to the recorder channels now leaves the anatomical wiring, the acquisition transfer function and the unobserved chest trajectories unresolved. Its original five-array return is legal. It passes every shape, physical, repeatability and gradient test and fails on measured errors in all four regimes.

The private recovered files in a-controls/r0_winner/utils came from replaying the file edits at steps 10, 11, 14, 20, 24, 27, 43, 52, 53 and 59 of trial bme-161-iclr-se-diff-simulator-a__i8ZzeNE. The final printed excerpts agree. The original session did not export a workspace snapshot. The two SHA-256 values are 5efd2e2f933a4144ae0f5be277c3e54c25b9ab6b8e5dcc7c20b86e4578ee62cf (calibration) and 4d70738eac37f5c076643837aac2e9fa87cb422fb3dee2f9ab1084c98190208a (trainer). The installer copies these files unchanged. The archived_task replay matched every one of the original 72 regime scores and six pooled scores exactly at reward 1.0. See prove_recovery.sh and runs/r1/locked/recovery.log.

## Structural changes

* The generator releases one visit at a time. At each of five commits the fit receives the previous anatomical eta plus at most 9500 finite doubles of auxiliary memory. The verifier copies the result and completes its held-out training and waveform checks before requesting the next visit. A repeat after an unrelated subject checks the entire sequence and memory. The first visit establishes canonical wiring. Later visits can change terminal order while a chest reference imbalance propagates limb errors to the other plane. Two or three chest channels disappear completely, with additional one-sided challenge loss.
* Physical evolution occurs in 95 normalized waveform coordinates. Four common spatial and timing modes plus independent innovations move the hidden state. Per-visit instrumentation adds unknown low-pass lag, high-pass response, trigger errors, heteroscedastic colored noise, drift, motion steps and bursts. The query asks for the contemporaneous unfiltered anatomical state. Reference calibration propagates the joint uncertainty, compares competing cable assignments on ambiguous panels and estimates geometry, gains, lag and constrained clock deviations together. The solver gets the forward laws and absolute limits only.
* Four regimes cover repeated reconnection, slow instrumentation, high motion with heavier dropout, and amplified axis and recovery changes. Each has 48 subjects. A run covers 960 commits and 3840 held-out beats. Each visit gets a decoder input hook, full gradients for each of three losses and an independent frozen decoder for reference calculations. The six pooled and 24 regime limits include a separate blackout error. All earlier voltage, order, width and drive barriers stay hard. Only a zero-input smoke ships.
* The strong comparator has the same acquisition model, artifact treatment, permutation logic, nonlinear refinement and exact trainer. It carries marginal variance and uses the correct marginal process power for each coordinate while omitting spatial and posterior cross-covariances. The static control holds the full enrollment fit. The standalone path retains calibration and physical losses but substitutes differentiable interpolation and channel features for the decoder. The untouched starter runs only its smoke. The last two fail training, so their quantitative scores are unavailable.

## Frozen Docker runs

Receipts live under runs/r1/locked. Each used docker run --rm with no network, two CPUs and 4 GiB, plus the verifier's 3072 MiB combined peak RSS cap. Times include the full test shell. The two panels use root seeds 8429137 and 308161. Only the generator seed changes. Within each pair, all per-subject metrics, means and non-resource checks agree exactly. The slowest oracle took {slow:.3f} seconds, leaving {600/slow:.2f}× under the 600 s limit. Highest oracle combined peak RSS was {memory:.1f} MiB.

| Run | Reward | Checks | Failed regimes | µV | mV/s | Atrial µV | Late µV | Outage µV | Guidance % | Seconds | MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{matrix}

## Continuous error and headroom

Parentheses give 100 × (1 − measured / ceiling), before display rounding. The range across both panels and all 30 comparisons per panel is {min(margins):.2f}% to {max(margins):.2f}%. The table uses the first run for each repeated pair. Contract ceilings were checked directly against the receipts.

| Run | Scope | Voltage µV | Slew mV/s | Atrial µV | Late µV | Outage µV | Guidance % |
|---|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(cells)}

## Calibration and reproduction

The first pilot exposed ambiguous limb assignments on two subjects. The revised estimator compares a second plausible assignment with the same innovation criterion. The 22- and 36-subject pilot panels showed excessive variation on the guidance axis. Extending the panels in order to 48 subjects retained all original streams. The last pilot supplied the ceiling calibration before evaluating a new validation seed. No subject was discarded. Full panel receipts are distinct from development pilots. The validation workload file is compared byte for byte after replacing just the seed. Private audit_round1.py checked the generator geometry, data separation, timing, missingness, filter recursion, normalized state and all six terminal assignments. The two final panels contained 514 and 532 wiring changes.

Rebuild with ./verify.sh build, then run ./verify.sh dev1 dev2 fresh1 fresh2 r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop and ./prove_recovery.sh. Run python3 check_results.py for verdicts, counts, independent mean reconstruction and manifest checks. The build tag is bmebench-a-{base.name}:r1. Clean it with docker rmi -f after testing. Public hashes are in PUBLIC-HANDOFF.md. Prior B and C decisions apply to Round 0 only.
"""
(base/'A-REPORT.md').write_text(summary)
old=json.loads((base/'r0-archive/A-STATUS.json').read_text())
old.update(status="ready_for_b",round=1,wrong_controls_failed=5,strong_baseline_failed_regimes=4,
           real_system_mechanisms=['Causal five-visit ECG calibration and correlated morphology evolution',
           'Limb permutation, chest reference coupling, analog filtering and electrode loss',
           'Decoded DDPM guidance through physical and spectral losses'],
           subjects_per_regime=48,regimes=4,commits=960,oracle_rewards={n:read(n)['reward'] for n in oracles},
           controls={n:read(n)['reward'] for n in negative},headroom_pct=[min(margins),max(margins)],
           min_runtime_factor=600/slow,oracle_peak_rss_mib=memory,receipts='runs/r1/locked')
(base/'A-STATUS.json').write_text(json.dumps(old,indent=2)+'\n')
