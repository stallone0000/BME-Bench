import json,csv
from pathlib import Path
a=Path(__file__).resolve().parent
e=a/'r2-evidence'
s=json.loads((a/'A-STATUS.json').read_text())
assert s['round']==2
rows=list(csv.DictReader((e/'reductions.csv').open()))
runs=s['runs']
lines=[]
def add(t):
    lines.append(t)
add(f"""# Role A · Iterative hardening, Round 2

**Ready for independent verification.** The frozen reference passed 76/76 checks in each of six Docker runs. At every one of the 42 numerical gates the headroom across development and two fresh suites was {s['minimum_headroom_percent']:.3f}% to {s['maximum_headroom_percent']:.3f}%. The slowest reference run had {s['runtime_factor']:.2f}× headroom against the inner deadline. The archived winner and five other controls scored 0.0. The archived winner exceeded 35 limits even with the remaining four scans of every regime assigned zero error.

## What changed

This iteration starts from easy-pool's solved Round 1 task. Its earlier internal repair reports use a different round count. The previous B report was read before changes. The existing B and C reports and status files refer to the archive. PUBLIC-HANDOFF.md and r2-freeze.sha256 identify this iteration.

The locked scanner, both expert forward definitions, both editable legacy stubs and the wrapper API survive unchanged. audit_r2.py checks the temporal and network forward definitions by AST against pinned upstream source and scans all 19 task files for identifying strings. The task adds only the contract and five Python files to the base image. The miniature smoke call checks interface and finiteness. See PROVENANCE.md for the original implementation and the boundary of the synthetic research model.

* Each block draws an independent latent orientation shared by the subject and matched runs. A signed pair rotation preserves innovation energy before parcel-specific event carry. Ordered library selection alone now misrepresents the cohort covariance.
* Five vascular territories cut across the five acquisition packets and six networks. Tone drives both background response and the fraction diverted into delayed downstream drainage. Transport conserves signed contrast including ending inventories. The simulator checks the balance every frame. Spin history also attenuates the mixed signal multiplicatively. None of these states resets during gaps or between windows. These are phantom dynamics, with no clinical validation claim.
* Each network undergoes four outages. Change measures parcel-to-network differences at all four transitions. Averaging the source parcels first can cancel large errors. Five scans per regime stabilize the guards. The six regime distributions and exact blind generation instructions are in the private handoff. All time points within a scan remain available together.
* The resource monitor enforces 1.75 GiB including scoring and the model, sampled every 0.2 s. The 840 s inner and 900 s outer budgets accommodate 30 scans, replay and extra forward physics on a shared ARM64 host. Each Docker invocation uses two CPUs, 4 GiB outer memory, no GPU and no network. Integrity checks, input fingerprints and a separate scoring process protect ordinary evaluation. They provide no hostile-root isolation.

## Reference and independent checks

The reference fits event innovations, transit, nuisance, motion and tone in a single robust inverse problem. It propagates storage forward and downstream residuals backward. The motion derivative includes both transfer and attenuation. It compares both orientation hypotheses and dominant-network covariance costs for each bank, then uses the resulting rotated spatial prior in later updates. The refinement uses centered profile overlap and coefficient uncertainty for full and windowed connectivity. The reference sees the same masked readout and scan parameters as a candidate.

An independent recurrence implementation tested one full-sized scan from each regime. The largest forward discrepancy was below 5.3e-15. Adjoint discrepancies were below 3.6e-13 and centered finite-difference Jacobian discrepancies below 1.6e-10. Temporal FC matched NumPy to within 1.6e-15. See r2-evidence/physics.py and physics.log. The verifier checks signal-space membership, nonconstant columns, temporal Pearson, range, diagonal, symmetry, PSD, scanner calibration, integration, input immutability and exact interleaved replay. evidence_r2.py recomputes all reductions independently from individual errors, checks the two validation suite diffs, and compares every non-resource result across repeat runs.

## Calibration and validation

The three pilots used bases 1297153027, 32280405 and 7701584. The development pilot used the previous first six rows and pooled limits during measurement and ran in row order. The two others used nonbinding measurement limits. Their rewards are excluded. All 90 error vectors were retained. For each regime metric, the ceiling is the mean of its three pilot RMS values divided by 0.798, with a floor at the largest divided by 0.842. Pooled metrics use 0.818 instead of 0.798. Round ceilings up to six decimal places. See calibrate_r2.py and r2-evidence/calibration.txt.

The task and five mandatory controls were hashed before validation. The fresh seed bases were {s['validation_seeds'][0]} and {s['validation_seeds'][1]}. Each base and scan index define a separate random stream. Only the base changed. No validation draws were discarded or used to adjust ceilings. An early private launch before build completion had an empty seed and stopped at import before any draw. The runner now rejects missing seeds. An extra dev run on the pilot image is excluded. All final runs below used the rebuilt image. Headroom = 100 × (1 − error / ceiling). Runtime, memory, replay and validity are separate hard gates. Independent future draws will vary.

| Run | Reward | Checks passed | Numerical misses | Regimes missed | Seconds | Peak bytes |
|---|---:|---:|---:|---:|---:|---:|""")
for name,r in runs.items():
    add(f"| {name} | {r['reward']} | {r['checks']['pass']}/{r['checks']['total']} | {r['failed_limits']} | {r['failed_regimes']} | {r['seconds']:.3f} | {r['peak_bytes']} |")
add("""
## Mechanical comparison

recover_r1.py reads the recorded workspace writes at 43 and 50 and applies the seven recorded patches to the three solver files. No trial command is executed. The control directory includes only these files and the copy script. The historical 1.0 receipt is in the supplied Harbor trial. A fresh timed replay against the archived verifier also passed all 106 checks for 1.0 in 556.866 s. verify_archive.py compares the reconstituted model with its original six errors at all 24 archived scans. The reverse-order tail cross-check runs separately to make that comparison independent of the old runtime cap.
""")
add("All 144 per-scan errors matched the recorded trial exactly. See r2-evidence/archive-comparison.txt.")
add("""
The Round 2 scorer takes one scan in each regime before the early lower-bound check. For one scan error x the regime lower bound is x/√5. Pooled lower bounds include the same zero completions. Every remaining contribution is nonnegative. The archived solver returns valid matrices but fails this numerical test in all six regimes. Its first retained error is 0.611237, implying at least 0.27335 against R01's 0.143676. Static uses weighted basis and nuisance regression with pooled covariance shrinkage and also fails after one sweep. Standalone produces a prediction archive, but the wrapper still enters the legacy mask call, as does nop.

The strong control uses a mean-flow compartment approximation. It retains the delayed reservoir, estimates vascular background, transit, nuisance, spin attenuation and packet transfer jointly, treats unresolved flow modulation as additional variance, and estimates oriented population patterns and posterior FC. It completes all 30 scans and replay. It passes Cohort but fails the other five axes in every regime. A sixth control combines full nonlinear acquisition recovery with the archived oracle's recruitment scoring. It fails only the seven Cohort checks. The two controls isolate separate sources of difficulty.

### Pooled errors

| Axis | Limit | Dev | Validation 1 | Validation 2 | Winner lower bound | Mean flow | Old recruitment |
|---|---:|---:|---:|---:|---:|---:|---:|""")
for r in rows:
    if r['family']=='Pooled':
        add('| '+r['axis']+' | '+' | '.join(f'{float(r[k]):.7f}' for k in ['limit','dev','validation','second','winner_lower_bound','mean_flow','old_routing'])+' |')
add("""
### Headroom by metric

Each entry gives the minimum and maximum percent headroom over the three distinct suites. r2-evidence/reductions.csv contains all values. Each run directory contains results.json, reward.txt and run.log.

| Regime | Retained | Censored | Run | Windows | Change | Cohort |
|---|---:|---:|---:|---:|---:|---:|""")
for i in range(0,len(rows),6):
    line=[rows[i]['family']]
    for r in rows[i:i+6]:
        v=[float(r[k]) for k in ('dev_margin_pct','validation_margin_pct','second_margin_pct')]
        line.append(f'{min(v):.2f}–{max(v):.2f}')
    add('| '+' | '.join(line)+' |')
add("""
## Reproduction

Run from the benchmark root. The verification script uses disposable Docker containers, a read-only verifier mount and isolated result directories. Use fresh output directory labels for additional runs.

```bash
id=bme-117-npjdigitalme-braincsd-a-hierarchic
a=authoring/$id
(cd tasks/$id && sha256sum -c ../../$a/r2-freeze.sha256)
(cd "$a" && sha256sum -c r2-evidence/before-validation.sha256)
docker build -t bmebench-a-$id:r2 tasks/$id/environment
for base in dev 403128514 1050512263; do
  for n in 1 2; do "$a/verify-r2.sh" oracle "$base" "repeat-$base-$n"; done
done
for case in r1_winner strong_competent_baseline decoupled_or_static standalone_bypass nop uncoupled_recruitment; do
  "$a/verify-r2.sh" "$case" dev "repeat-$case"
done
docker rmi -f bmebench-a-$id:r2 || true
```""")
(a/'A-REPORT.md').write_text('\n'.join(lines)+'\n')
