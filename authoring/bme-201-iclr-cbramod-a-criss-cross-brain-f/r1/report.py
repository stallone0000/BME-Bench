"""Render evidence only after the acceptance gates have passed."""
from check import *
import shutil

main()
summary=json.loads((here/'summary.json').read_text())
dev,fresh=read('dev-1'),read('fresh-1')
winner=summary['r0_winner']
seed=(here/'fresh-seed.txt').read_text().strip()
metrics=list(dev['aggregate_means'])
oracle_labels=['dev-1','dev-2','fresh-1','fresh-2']
worst_time=max(summary[k]['elapsed'] for k in oracle_labels)
worst_mem=max(summary[k]['rss'] for k in oracle_labels)
regions=[]
for suite in [dev,fresh]:
    for c in suite['cases']:
        if 'worst' in c['details']:
            regions.extend(100*(1-x/1.255) for x in c['details']['worst'].values())
    regions.extend(100*(1-x/1.22) for x in suite['aggregate_means'].values())

lines=[f"""# Round 1 engineering report

The archived winner runs unmodified through the same three extension methods. It scored 1.0 on the archived task and 0.0 on the frozen sequential task. It completed {winner['frames']} scored triggers, passed all ten surveys and failed all forty later triggers. All six private controls scored 0.0. The reference passed 64/64 on each of four Docker runs. The smallest and largest margins across the five pooled readouts and all 25 regime ceilings on both seeds were {min(regions):.2f}% and {max(regions):.2f}%.

## Mechanism and grounding

The installed instrument retains the 200 Hz temporal and spectral paths, depthwise positional convolution, split spatial and temporal attention and masked voltage projection. See PROVENANCE.md for the paper and repository mapping. The read-only upstream checkout is at b9e961003214326972c567eff390e75b0287e32a. A seeded two-layer forward, masked readout input gradient and parameter state matched exactly in Docker. The MIT notice matches the upstream license. The synthetic electrical replay rig, current dipole model and scoring are benchmark extensions. Model weights are fixed at initialization. The limits describe phantom engineering quality and have no patient safety interpretation.

Five regimes each have two sessions and five triggers. The 768 parallel slots replay the same signed source drives at known site-specific gains. The survey is followed by narrower readouts, changing masks and pilots, unknown spatial contact changes, correlated line noise, and new corrupt lines. The contact perturbation acts on the full differential voltage before masking, with common-average referencing. Ocular and muscle drives load a decaying state whose contribution to later fields passes through the changing contacts. Each trigger is generated only after the previous return is cloned and scored. No future frame enters the prefix score. The verifier and submission share a Python process, so the interface and integrity checks assume compliance with the explicit prohibition on inspecting the harness.

The reference differentiates the supplied layers. It identifies survey support and directions from nuisance-projected subspaces with site replacements. Each subsequent fit uses a contact-dependent design, screens residuals for corrupted lines, and includes the full relaxation history. It uses healthy-row covariance and eliminates linear trial amplitudes while updating common source directions and each trigger's contact modes. Only the current estimates are returned. The reference reads no hidden labels, seeds, private modules or regime identifiers.

## Scoring audit

The verifier independently differentiates single covectors and applies contact changes directly in voltage space. It evaluates the local prefix Jacobian on the true healthy sets. It compresses the slot axis onto the span of all replay and nuisance drives for the nonlinear terms and includes orthogonal-complement variation of the linear amplitudes. An independent finite-difference check formed the full Jacobian and pseudoinverse on four successively longer prefixes with non-diagonal covariance, state carryover, missing rows and contact modes. The largest relative current covariance discrepancy was 3.73e−11. See r1/audit.py and r1/audit-locked.log.

The arithmetic mean limit is 1.22 and every regime maximum is limited to 1.255. Margins are 100 × (1 − observed / limit). Each table entry shows the observed ratio and its margin. The five metrics are the continuous reconstruction objectives. The calibration and repeat tolerances, rank, support, voltage, coefficient, fault and resource checks are separate pass/fail requirements.

| Readout | Dev mean | Dev maximum | Fresh mean | Fresh maximum |
|---|---:|---:|---:|---:|"""]
def cell(v,l):
    return f'{v:.6f} ({100*(1-v/l):.2f}%)'
for name in metrics:
    vals=[cell(s[key][name],limit) for s in (dev,fresh) for key,limit in [('aggregate_means',1.22),('aggregate_maxes',1.255)]]
    lines.append('| '+name.replace('_',' ')+' | '+' | '.join(vals)+' |')
lines.append("""
| Seed and regime | Missing voltage | Fast changes | Components | Nuisance | Neural lines |
|---|---:|---:|---:|---:|---:|""")
for label,r in [('Dev',dev),('Fresh',fresh)]:
    for c in r['cases']:
        if c['id'].endswith('_worst'):
            lines.append('| '+label+' '+c['family']+' | '+' | '.join(cell(v,1.255) for v in c['details']['worst'].values())+' |')
lines.append(f"""
## Execution and discrimination

Development root 307921 and fresh validation root {seed} each derive ten separate sessions. After freezing the complete task, r1/validate.sh drew the validation root from OS entropy. The only fresh-suite edit was the root constant. No acceptance thresholds or task files changed between those runs. The independent repetitions have identical per-frame results within each seed, and the verifier's full-session repeats had zero relative difference. Peak RSS was {worst_mem:.2f} MiB. The slowest reference took {worst_time:.3f} s, giving {570/worst_time:.2f}× headroom against the 570 s internal guard and {600/worst_time:.2f}× against the external limit.

| Run | Reward | Checks passed | Frames passed | Hard passes | Regimes failed | Seconds | RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|""")
for label in oracle_labels+controls:
    row=summary[label]
    frames=row['frames']
    lines.append(f"| {label} | {row['reward']} | {row['passed']}/{row['total']} | {row['frames_pass']}/{frames} | {row['hard_pass']}/{frames} | {len(row['regimes_failed'])} | {row['elapsed']:.3f} | {row['rss']:.2f} |")
    if label in controls:
        shutil.copyfile(here/(label+'.log'), a/'a-controls'/label/'verifier.log')
lines.append("""
A 0/0 frame count means the required interface was absent at the first call of every session. These controls received explicit interface failures. They did not time out.

* **r0_winner** comes from the recorded source creation in step 11 and patches 10, 15, 27, 29 and 43. r1/replay.py applies these edits to the archived starter. r1/winner.log records the trajectory and source digests. The replay matched the original trial's entire 21-check JSON excluding only time and memory. The same submission passed the new calibration tests, including direct independent probes. Maximum frame transfer error was 1.59e−6 against the 3e−5 tolerance. The smallest post-survey source error ratio was 335.38 against the 1.255 ceiling. Its independent per-frame estimates cannot account for changing loading or relaxation.
* **strong_competent_baseline** uses the complete joint tracker, exact calibration and all time points. It weights by each line's marginal variance. All 50 hard checks passed. Ignoring the off-diagonal covariance violated the ceilings in all five regimes and the pooled nuisance and neural line limits. During design a milder interference model let this baseline pass four regimes. The final acquisition model increased covariance condition numbers to 120 and 240 with fixed average variance and unchanged score thresholds.
* **short_memory** uses full correlated noise and the same joint fit with a two-trigger finite impulse approximation to the relaxation. Across ten sessions it passed all 30 frames through trigger two, then failed all 20 frames where older polarization contributions first matter.
* **decoupled_or_static** is the archived reference solver with exact calibration, support replacements, fault rejection and direction refinement on each isolated trigger.
* **standalone_bypass** is a functioning direct end-to-end sensitivity and replay decoder. Its direct path passed the numerical and hard requirements on a separately exercised five-trigger session in the audit. It supplies no integration methods, so the required verifier calls fail.
* **nop** leaves the starter untouched.

## Reproduction and handoff

r1/frozen.sha256 covers the full task. PUBLIC-HANDOFF.md covers the complete public surface. The public context contains one schema-only call, no verifier or oracle, and no paper, mirror or machine identifiers. Previous B and C reports refer to the archived round. The current task includes a working private verifier for independent review.

Use the image tag bmebench-a-"""+a.name+""":r1 with the environment directory as build context. The authoring run.sh takes a mode and log label. For the archival positive check use r0_winner archive. For the winner and the diagonal-noise baseline use the corresponding control name as both arguments. Use oracle dev-1 for the first reference run. Then run bash r1/validate.sh for the remaining evidence. It reuses the recorded fresh seed when present. The wrapper sets the four thread limits, two CPU cores, no network, 3 GiB memory, automatic removal and an exit cleanup trap. All logs are under r1 and each control has its own verifier.log. Run python3 -B r1/check.py to recheck evidence and compare with the original archived trial. Remove the scoped image after testing.
""")
(a/'A-REPORT.md').write_text('\n'.join(lines))
status=json.loads((a/'round0/A-STATUS.json').read_text())
status.update(status='ready_for_b',round=1,real_system_mechanisms=[
    'masked time-frequency encoding and spatial-temporal attention calibration',
    'causal shared-drive replay under changing electrode loading and common-average referencing',
    'multi-trigger relaxation from ocular and muscle activity',
    'correlated differential line noise and changing faulty rows',
    'healthy-prefix Fisher normalization for five readouts'],
    wrong_controls_failed=6,strong_baseline_failed_regimes=len(summary['strong_competent_baseline']['regimes_failed']),
    r0_winner_archive=1.0,r0_winner_reward=summary['r0_winner']['reward'],
    oracle_rewards=[summary[k]['reward'] for k in oracle_labels],
    dev_seed=307921,validation_seed=int(seed),regimes=5,sessions=10,frames=50,
    margin_percent=[min(regions),max(regions)],runtime_headroom=570/worst_time,
    evidence='r1/summary.json',manifest='r1/frozen.sha256')
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
