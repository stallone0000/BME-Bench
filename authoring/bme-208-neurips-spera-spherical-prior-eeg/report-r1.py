from pathlib import Path
import json, re, runpy
a=Path(__file__).resolve().parent
e=runpy.run_path(str(a/'check-evidence.py'))
e['check']('fresh-r1')
folder, data, scores, reward, names, groups = (e[k] for k in ('folder','data','scores','reward','names','groups'))
lines=[]
out=lines.append
def row(*items):
    out('| '+' | '.join(str(i) for i in items)+' |')
def header(*cols):
    out('')
    row(*cols)
    row(*(['---']*len(cols)))
out("""# Role A engineering report, Round 1

The original winning patch reproduced its six recorded scores exactly to the logged precision. It scored 1.0 on the archived task and 0.0 on the final streaming task. The upgraded Gaussian baseline missed five of six metrics in every regime. The oracle met all 30 continuous limits in both corpora and reproduced every case on a second run.

## System and upstream boundary

The commit checked locally was 8fcefeda3d5021148376ac82599f6219a6f5f732. See PROVENANCE.md for the source map and UPSTREAM-LICENSE.txt for the distribution terms. The fixed spatial and encoder prefixes, attention layers, configuration and views are unchanged. The calibrated PairwiseLegendreBias generates both the original and moving fields. The frozen hybrid EEGEncoder uses the Legendre anchors and pair bias. The verifier runs encode_teacher_targets and compute_logspec_view on assembled two-second signals. The phantom, front end and fault dynamics are benchmark extensions. This is synthetic instrument validation with a deterministic small probe. It makes no clinical or pretrained-model accuracy claim.

Each gate exposes a single 50 ms packet. The simulator yields copies, the verifier snapshots all three outputs and only then does the generator advance. There is zero lookahead across packets. Within a packet the full burst is available. The electrode baseline integrates motion, contact, ocular and neural voltage at every tick, even without readout. A renewed contact resets the clock draw. Gain changes, cap rotation and partial montage overlap complicate both the subsequent measurements and their interpretation. Outputs stay in the nominal neural field space under a hard subspace check. The verifier checks input and weight immutability, fixed bytes, repeated streams and resource limits. Candidate and reference modules run in the same Python process under the contract's restrictions on introspection.

The four populations stress cap motion with short bursts, frontal slow rhythms with high ocular load, sparse rewiring with absent sites, and strong cable traction. A preliminary 64-recording mobile group gave timing margins up to 25.56% after initial calibration. We doubled that population, retained its first 64 dev recordings, and revised the affected limits before a new holdout draw. The other groups each have 64 recordings. Pooled scores weight all 320 recordings equally. Each suite therefore commits 12,800 scored packets plus 160 replay packets. Earlier pilot evidence stays in logs/r1. Final evidence lives in logs/r1-final.

## Oracle

The continuous state carries both oscillator quadratures, two motion gains and one baseline per physical electrode. Within a packet the solver constructs Gaussian observation and endpoint maps. It marginalizes filtered colored fault voltage jointly with the missing offset, including the cross-covariance with the final baseline. It passes the discrete joint law and moment-matched continuous state across packets. The latter approximation loses some discrete-continuous dependence. The 32 centered draws approximate each packet's posterior and need no future observations. A separate dense lag-covariance calculation in a-controls/physics_check.py agreed within 4e-10 on first-packet joint probabilities and 3e-16 on the next discrete prediction in four independent checks.

## Frozen Docker results

The final verifier uses dev base 720328 and validation base 1713508148. Only the seed differs. The final contract, verifier and solution hashes are recorded in frozen.sha256. Each suite ran twice in clean containers with the same per-case results, full precision pooled scores and 44/44 checks passed. Time includes the verifier shell and interpreter startup, measured in whole seconds. The timeout is 600 s. Headroom is 100 × (1 − score / ceiling).""")
runs=['dev-oracle','dev-repeat-oracle','fresh-r1-oracle','fresh-repeat-oracle']
def elapsed(run):
    return int(re.search(r'elapsed (\d+)',(folder/run/'log').read_text())[1])
header('Run','Reward','Time (s)','Margin','Peak RSS (MiB)','Headroom range')
for run in runs:
    margin=[r['headroom_pct'] for r in scores(run).values()]
    row(run,reward(run),elapsed(run),f'{600/elapsed(run):.2f}×', data(run)['summary']['peak_rss_mib'],f'{min(margin):.3f}–{max(margin):.3f}%')
out('\n### Scores and headroom\n\nEach cell gives score and percentage headroom.')
header('Corpus','Population',*names)
for run in runs[::2]:
    for g in groups:
        rows=[scores(run)[g+'.'+key] for key in names]
        row(run,g,*[f"{r['value']:.6f} ({r['headroom_pct']:.2f}%)" for r in rows])
out("""
## Adversarial controls

The winner is the unadapted workspace patch extracted from trajectory steps 9, 10, 25, 26 and 32. See a-controls/r0_winner. The archived replay uses the original 120 recordings. On the new interface its gate likelihoods still run, but its backward scans have no future packets, and its observation law omits the moving field, motion pickup and electrode memory.

The strong control shares the full gate likelihood, filtered fault response, posterior sampling and discrete transition with the oracle. It propagates the continuous design covariance through the actual history of settings while treating each packet as a new estimation problem. It avoids feeding previous continuous voltage estimates into the next inverse. The static control uses the nominal prior covariance, mean burst start and spatial minimum mean-square estimator. Both produce valid ensembles. The standalone polynomial and static estimator is installed as predict.py outside the prescribed extension API. Like the untouched starter, it fails at the missing spatial extension. The three integrated negative controls completed all 320 recordings and passed every hard check.""")
header('Control','Reward','Seconds','Misses by regime in contract order','Pooled misses')
for mode in ['r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']:
    run='dev-'+mode
    rows=scores(run)
    missed=[sum(not rows[g+'.'+key]['passed'] for key in names) for g in groups] if rows else []
    row(mode,reward(run),elapsed(run),', '.join(map(str,missed[:-1])) or 'field gate',missed[-1] if rows else '—')
header('Pooled result',*names)
for run in ['r0-recheck-r0_winner','dev-r0_winner','dev-strong_competent_baseline','dev-decoupled_or_static']:
    row(run,*[f"{data(run)['summary']['pooled_scores'][key]:.6f}" for key in names])
out("""
The archived diagnostics used log loss. Round 1 uses root Brier scores throughout. Compare each run to its own ceilings.

## Reproduction

Build the environment with tag bmebench-a-bme-208-neurips-spera-spherical-prior-eeg:r1. Use run-r1.sh with the control name or oracle, optionally followed by fresh-r1, fresh-repeat, dev-repeat or r0-recheck as appropriate. The runner uses automatic removal, two CPUs, all four library thread caps, offline networking, 3 GiB and an exit cleanup trap. Run check-physics.sh for the independent calculation and python3 check-evidence.py fresh-r1 for the cross-run audit. The public manifest is in PUBLIC-HANDOFF.md. The existing B and C reports document the archived round only.
""")
(a/'A-REPORT.md').write_text('\n'.join(lines))
status=json.loads((a/'logs/r1/setup/A-STATUS-r0.json').read_text())
status.update(status='ready_for_b',round=1,recordings_per_suite=320,regimes=4,continuous_checks=30,
    oracle_rewards=[reward(run) for run in runs],runtime_margin_min=round(600/max(map(elapsed,runs)),2),
    oracle_headroom_pct=[min(r['headroom_pct'] for run in runs for r in scores(run).values()),max(r['headroom_pct'] for run in runs for r in scores(run).values())],
    r0_winner_reward=0.0,wrong_controls_failed=5,strong_baseline_failed_regimes=4,evidence='logs/r1-final',
    real_system_mechanisms=['Moving spherical electrode geometry and clean reference grid','Causal 50 ms packet commitment with electrode RC memory','Coupled contact and burst renewal with persistent motion gains','Frozen EEG attention, masked token fidelity and spectral uncertainty'])
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
