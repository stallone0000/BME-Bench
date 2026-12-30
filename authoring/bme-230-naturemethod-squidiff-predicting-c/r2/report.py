from check import *

data=check()
def table(head,rows):
    return '\n'.join('| '+' | '.join(str(v) for v in row)+' |' for row in [head,['---']*len(head),*rows])
def ratios(key):
    f=data[key]['families']
    return table(['Plate']+scores,[[p]+[f"{f[p]['ratios'][k]:.5f}" for k in scores] for p in plates+['pooled_sla']])
def trial(key):
    r=data[key]
    s=r['summary']
    return [key,r['reward'],f"{r['counts']['pass']}/53",r['wall'],s['worker_wall_sec'],s['peak_rss_mib'],f"{r['peak']:.1f}",f"{600/r['wall']:.2f}×",f"{400/s['worker_wall_sec']:.2f}×"]
margins=[m for key in runs for m in data[key]['margins']]
worker=min(400/data[k]['summary']['worker_wall_sec'] for k in runs)
verifier=min(600/data[k]['wall'] for k in runs)
peak=max(data[k]['summary']['peak_rss_mib'] for k in runs)
def performance(key):
    r=data[key]
    return [key,r['reward'],f"{r['counts']['pass']}/{r['counts']['total']}",r['wall'],len(r['bad']) if key!='nop' else '—',len(r['score_bad']) if key not in ('nop','standalone_bypass','decoupled_or_static') else '—']
def optical(key):
    return data[key]['families']['optical_continuity']['ratios']['Capture']
def bounds():
    rows=[]
    for score in scores:
        values=[data[k]['families'][p]['ratios'][score] for k in runs for p in plates]
        pools=[data[k]['families']['pooled_sla']['ratios'][score] for k in runs]
        rows.append([score,f'{max(pools):.8f}',f'{max(values):.8f}',f'{100*(1-max(pools)/1.20):.4f}%',f'{100*(1-max(values)/1.24):.4f}%'])
    return table(['Loss','Worst pool','Worst plate','Pool margin','Plate margin'],rows)
old=json.loads((d/'previous/A-STATUS.json').read_text())
status={k:old[k] for k in ('task_id','subdomain','stack','gpu_required','repo_url','commit_sha')}
status.update(real_system_mechanisms=[
    'Frozen semantic encoding, source inversion and conditional DDIM reconstruction',
    'Recirculating three-chamber response with visit-specific flow order and inlet memory',
    'Finite irreversible uptake, individual meters and shared balance at service',
    'Dual-color valve residue, two cartridge assignments and volume-dependent optical continuity'],
    regimes=6,wrong_controls_failed=len(controls),controls={k:data[k]['reward'] for k in controls},
    strong_baseline_failed_regimes=len(data[mandatory[1]]['score_bad']),
    winner_failed_regimes=len(data['r1_winner']['score_bad']),
    oracle_rewards={k:data[k]['reward'] for k in runs},headroom_pct=[round(x,4) for x in (min(margins),max(margins))],
    min_verifier_speedup=round(verifier,2),min_worker_speedup=round(worker,2),peak_worker_mib=peak,
    control_manifest='r2/controls.sha256', public_manifest='PUBLIC-HANDOFF.md',
    comparisons=len(margins), checks_per_oracle=53, deterministic_repeats=True,
    evidence='r2/logs',manifest='r2/frozen.sha256',dev_seed=71952491,fresh_seed=int(seed),
    output_sha256={k:data[k]['summary']['output_sha256'] for k in runs})
status=dict(status='ready_for_b',round=2,**status)
report=f"""# Role A report for Round 2

## Result

The unchanged Round 1 winner scored 0.0. All six plates exceeded at least one continuous limit, and every pooled score failed. The stronger approximation passed the hard constraints and failed continuous limits on {status['strong_baseline_failed_regimes']} plates. The oracle passed all 53 checks on both development and fresh validation plates twice. All seven private controls earned 0.0. These results cover the Role A verifier. Independent Role B review and a new solver trial remain outstanding.

## Scope and provenance

I read the complete prior B report before editing. The archived task stays intact. The original modules, CPU engine and trained checkpoint match Round 1 byte for byte. I rechecked the upstream commit recorded in PROVENANCE.md and retained the private license. The original semantic encoder and both directions of the diffusion clock reconstruct the atlas used in the observation law and expression score. The task runs on the ARM64 compbio-gpu base with two CPU cores. All aliquots, instrument laws and calibration values are synthetic. They carry no claim of clinical validation.

The public surface remains three method bodies and a one-well shape and normalization check. PUBLIC-HANDOFF.md lists the public files. The archive members and task files passed the identity scan. The private tests adapt the previous harness, edge cases, atlas calibration and conditional losses. They include a new forward generator and inference reference. The prior B and C reports and status files are historical.

## Structural changes

1. The current flow order determines which old chamber feeds the inlet and which already-updated chambers feed the other two. A response tensor couples the upstream state, old local state and new local state. Inventory acceptance normalizes the whole triple after that interaction. A product of independent lineage transitions misses both the path weights and the old-state denominator.
2. A service event splits two uncertain cartridge assignments. Paths, cumulative uptake and residual valve signal persist across service. An optical continuity measurement depends on both rows and the exact intermediate well volume. The plate balance observes the sum of those volumes. A scalar evidence per well and reader row cannot represent that information.
3. The worker must conserve every observed individual volume and the common balance to 1e−5. The maximum plate combines 12 wells, 10 visits, 24 genes, supply 10, and four possible rows per well on each cartridge. Its three groups of four sockets per cartridge admit 24⁶ = 191,102,976 paired registrations before volume uncertainty. The chamber, mode and inventory state alone has 351,384 possibilities per well. Memory and time apply to the whole worker.
4. The system remains offline. Cumulative spend is irreversible, and the second cartridge informs pre-service estimates. The task uses conservation and compute bounds for the resource requirement.

## Hidden plate design

| Plate | Wells × visits | Genes | Supply | Challenge |
|---|---|---|---|---|
| return_lag | 6 × 5 | 4 | 5 | Upstream maturation propagates through successive chambers and feeds the next inlet. |
| direction_changes | 6 × 6 | 7 | 5 | Chamber order and the response to upstream phase vary across visits. Registered pulses interrupt the uncertain periods. |
| depletion_front | 6 × 6 | 5 | 4 | Alternating uptake and preference for a single active chamber compete as the well approaches exhaustion. |
| delayed_panel | 6 × 10 | 24 | 10 | The final two visits have much higher transcript gain, so post-service evidence influences early estimates. |
| optical_continuity | 8 × 4 | 2 | 4 | A stable valve is visible only through the second reader and an ambiguous continuity check. |
| crossed_banks | 12 × 10 | 24 | 10 | The second cartridge shifts the boundaries of four-row socket groups. Both banks and the common balance constrain each posterior. |

## Validation method

The solution applies upstream-indexed transition matrices in the current order and propagates the transpose in reverse order. It joins left and right messages at the break, carrying the conditional volume through a log-space sum over two occupied row sets. The verifier rotates the chamber axes, slices destinations by activity, and combines volume polynomials by convolution over remaining reader sets. It propagates evidence from all other wells before reducing to the required marginals. These implementations share the mathematical law and frozen modules. They were written in the same authoring pass.

A third calculation in r2/brute.py enumerates 24⁴ paths per well on a restricted-support two-well, three-visit assay, both permutations of both cartridges and both compatible volume splits. All eight joint alternatives have positive posterior mass. Maximum absolute differences were 7.78e−16 or smaller for the verifier and 1.12e−15 or smaller for the oracle. See r2/logs/brute.log.

The dev seed is 71952491. After freezing the task I drew {seed} for the fresh suite. Only the scored base seed changes. The boundary fixtures are identical. Repeated runs match byte for byte on concatenated numerical outputs for each suite, including every scored plate. The two different suites have different output digests. Each run also includes an internal identical-input replay and direct input immutability check.

{table(['Run','Reward','Checks','Wall s','Worker s','RSS MiB','Container MiB','Verifier margin','Worker margin'],[trial(k) for k in runs])}

Verifier margin uses 600 seconds divided by the shell time around test.sh. Worker margin uses 400 seconds divided by the full subprocess wall clock including startup. RSS limit is 2048 MiB. The lowest measured margins are {verifier:.2f}× and {worker:.2f}× respectively. Each manual container ran offline with automatic removal, a signal cleanup trap, 4 GiB, two CPUs and all four required thread settings at two.

## Continuous limits

Each plate uses expected conditional losses for all five outputs. Each reference risk is strictly positive. Plate limits are 1.24 times the plate risk. Pool limits are 1.20 times the sum of reference risks compared with the corresponding sum of submission losses. The margin is 100 × (1 − observed ratio / limit). Across {len(margins)} comparisons it ranges from {min(margins):.4f}% to {max(margins):.4f}%. Exact constraints and resource limits are checked separately.

{bounds()}

## Adversarial controls

{table(['Control','Reward','Checks','Wall s','Failed plates','Plates over score limits'],[performance(k) for k in controls])}

A dash means the corresponding losses were unavailable after an earlier failure. The grader reports diagnostic losses if only balance fails. The failed hard check still forces zero.

* The winner is the recorded trial ending in Rtc9Qdn. The three literal patches and resulting source files are in a-controls/r1_winner. The script r2/verify_winner.py compares every patch with the session and applies each hunk against the Round 1 archive. The replay installs those two complete files with no adapter. It passed integrity, execution and all boundary checks. Shared volume errors ranged from 0.509256 to 4.07004 units. The score table below establishes a separate failure even if that constraint were relaxed.
* The strong control propagates a population state forecast in flow order and averages each response over the predicted upstream distribution. It keeps the complete joint smoother under those effective transitions, both permutations, optical evidence, every inventory constraint and the exact plate-volume sum. Its failures isolate the lost upstream dependencies.
* The decoupled forecast uses the correct atlas, separate kinetic priors and marginal valve transitions. It misses volume constraints. The standalone alternative uses direct interpolation in gene space and the full coupled inference routine. It fails the required model calls and calibrated atlas check. The unmodified starter raises NotImplementedError.
* Independent routing keeps exact local kinetics and plate balance but permits repeated rows. Omitting optical continuity retains both bijections and balance. Their capture ratios on optical_continuity were {optical('independent_routing'):.4f} and {optical('no_continuity'):.4f}. The fixture combines a six-socket ambiguity with a near-tied pair and distinct second-reader valve signals. The other five plates exercise flow memory, reversals, depletion, delayed high-information panels and crossed banks.

### Recorded winner

{ratios('r1_winner')}

### Population forecast with full plate inference

{ratios('strong_competent_baseline')}

## Reproduction and limits

See r2/README.md, r2/frozen.sha256, r2/controls.sha256, r2/logs, and r2/check.py. The checker validates exact file identities, seed isolation, control discrimination, repeated output digests, resource margins and all score margins. Measurements describe the frozen workloads on this host. The solver and verifier use scaled floating-point messages. Extremely ill-conditioned calibration tables outside the tested workloads can cause underflow. The task assumes compliant offline participants and uses a separate worker with structural checks and execution tracing.
"""
(a/'A-REPORT.md').write_text(report)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
