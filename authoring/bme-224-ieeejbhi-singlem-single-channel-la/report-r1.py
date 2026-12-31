from validate import *
from subprocess import run
controls=['r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
oracles=['dev','dev-repeat','fresh','fresh-repeat']
seed=(a/'fresh-r1.seed').read_text().strip()
run(['python3',a/'audit.py'],check=True)
run(['python3',a/'replay-check.py'],check=True)
for label in oracles:check_oracle(label)
for label in ['dev','fresh']:
 assert packet(label)==packet(label+'-repeat')
 assert quality(label)==quality(label+'-repeat')
for label in ['fresh','fresh-repeat']:
 tests=results/(label+'-tests')
 for p in (t/'tests').iterdir():
  assert p.read_text().replace('seeds = (11357611, 365564680986871)',f'seeds = ({seed})')==(tests/p.name).read_text()
for label in controls:
 assert reward(label)==0
 if label!='nop':
  check(label)
  assert checks(label)['candidate_subprocess_clean']['passed']
  assert checks(label)['wire_format_384_slots_and_uv_bounds']['passed']
assert len(failures('strong_competent_baseline'))>=4
assert len(failures('r0_winner'))==6
assert get('strong_competent_baseline')['counts']['pass']>=19
assert all(c['passed'] for c in get('strong_competent_baseline')['cases'] if 'metrics' not in c['details'])
for axis in keys:
 bounds=limits()
 assert bounds[0][axis] < (sum(v[axis]**2 for v in bounds[1:])/6)**.5
assert 'Interface OK' in (results/'smoke.log').read_text()
assert '3271729 floats 219 state entries' in (results/'smoke.log').read_text()
def details(label,case):return checks(label)[case]['details']
def peak(label):return details(label,'batch_perm_a_wire_and_hooks')['max_abs_uv']
def resource(label):return details(label,'memory_budget_gpu_2gib_total_3gib')
def views(label):return sum(details(label,f'pack_{i}_cuda_receive_and_hooks')['model_fwd_views'] for i in range(2))
def span(seq):return f'{min(seq):.2f}–{max(seq):.2f}%'
def metric_table(label):
 lines=['| Scope | '+' | '.join(keys)+' |','|---|'+'---:|'*6]
 for c in quality(label):
  v=c['details']
  lines.append('| '+c['name']+' | '+' | '.join(f"{v['metrics'][k]:.6f} ({v['headroom_pct'][k]:.2f}%)" for k in keys)+' |')
 return '\n'.join(lines)
def control_table():
 lines=['| Run | Reward | Checks | Missed regimes | '+' | '.join(keys)+' | Views |','|---|'+'---:|'*10]
 for label in ['dev']+controls:
  d=get(label)['counts']
  m=quality(label)
  vals=[f"{m[0]['details']['metrics'][k]:.5f}" for k in keys] if m else ['—']*6
  line=[label,str(reward(label)),f"{d['pass']}/{d['total']}",str(len(failures(label))) if m else '—']+vals+[str(views(label)) if m else '—']
  lines.append('| '+' | '.join(line)+' |')
 return '\n'.join(lines)
def runs():
 lines=['| Run | Reward | Wall s | 600 s / wall | RSS MiB | GPU MiB | Margins |','|---|---:|---:|---:|---:|---:|---:|']
 for label in oracles:
  v=resource(label)
  lines.append(f"| {label} | {reward(label)} | {wall(label)} | {600/wall(label):.2f}× | {v['total_rss_mib']} | {v['gpu_reserved_mib']} | {span(pct(label))} |")
 return '\n'.join(lines)
margins=pct('dev')+pct('fresh')
runtime=600/max(map(wall,oracles))
body=f"""# Round 1 verification · Role A

**Ready for independent verification.** The reference passed all 26 checks twice per seed pair. Across both 384-record cohorts, the 84 continuous comparisons have {span(margins)} headroom. The slowest complete verifier run left {runtime:.2f}× runtime margin. All five controls scored 0.0.

## What changed

An unmarked digital offset can affect multiple runs of samples after the analog signal has been conditioned and digitized. Run prevalence and duration change across six acquisition regimes. Each pairs two underlying EEG sources. All twelve original source classes remain. The parent retains pre-fault signals and passes only the observed quality traces to the candidate. A blink or an epileptiform spike can be genuine. Incorrect repair decisions affect the same decoded waveform used for both clients, all physical residuals and the contextual features.

The hard 164-slot packet and decoded ±100 µV bound remain. A new per-call allowance of 448 model views per input row limits receiver probing, with backward passes uncharged. The two new axes penalize slow-band error and the highest residual energy over every sliding 250 ms window. The verifier checks W, H, L, T, R0 and R48 independently at the pooled and recording-regime levels. Each pooled ceiling is stricter than the RMS of the corresponding six ceilings. Passing a pooled check cannot cover a failing stratum.

The model and adapter prefixes, numeric weights, two-offset receiver, decoder and one-tone smoke input are unchanged. The repository at 6db5b5af95f12b6180ffa762723a71ef06c92a4b differs from the shipped model through line 322 only in a docstring. A strict re-export reproduced all 219 entries (3,271,729 floats). See PROVENANCE.md and results/r1/smoke.log. The fault model and telemetry constraints are synthetic engineering extensions. The task makes no clinical or causal inference claim.

## Mechanical replay and controls

The original trial retained a rollout without a workspace snapshot. recover.py reconstructs both files in a-controls/r0_winner from logged listings and final edits. It checks both file sizes and the independent adapter excerpt. No original source digest was available. replay-check.py confirms all 52 archived quality numbers exactly at reported precision, with 33/33 checks and reward 1.0 on the archived task. The very same files run unmodified on the new interface and fail all six regimes even disregarding the budget. See results/r1/replay-check.log, replay.json and r0_winner.json.

{control_table()}

* The strong baseline receives the initial fault estimator, protects 95 low modes, selects the strongest 69 remaining amplitudes per trace and fits a nonlinear joint objective with both physical bands, local energy, waveform and both feature losses by 205 batched BFGS steps. It meets interface, wire, hooks and resource checks. Its fixed support limits its ability to trade low-band fidelity against both clients.
* The decoupled control uses the reference support search and physical losses while optimizing neural fidelity for client zero alone.
* The bypass gets the same fault estimator and minimizes real-valued waveform error by magnitude truncation before quantizing. It implements the probe but omits the receiver during transmission.
* The unedited starter stops at its unimplemented receiver. Missing metrics are shown as dashes. No other control needs an exception to fail.

## Reference and validation

The reference scores possible offset intervals by their effect on stop-band residual energy, then searches spectral supports using the joint contextual Jacobian and compensated elimination. A nonlinear refinement balances both feature grids, slow and fast content, total error and a smooth local concentration penalty. The actual judge takes a hard maximum over all valid windows. The final quantized packet is decoded in float64. If necessary the amplitudes are scaled with a rounding allowance of √164/256 µV, which follows from orthonormal synthesis. The edge probe peak was {peak('dev'):.6f} µV.

### Calibration history

The initial 192-row developer run used 11357611. The initial independent run on 857909727595699 passed but four margins were outside the target range. On 1081528029614127 two margins fell outside the requested band despite a pass. A third trial with 365564680986871 passed but reached 29.27% sleep low-band margin. All three are calibration runs. To reduce sampling variation each verification now includes two independent 192-row batches. The development pair uses 11357611 and 365564680986871.

A first enlarged validation pair (555529962535326, 954326949124798) exposed one misidentified offset and failed. The 56 Hz estimator confused two samples of +32 µV with four samples of −16 µV. Moving the stop-band filter cutoff to 55 Hz used more transition-band information. All other solution logic, the verifier and thresholds remained fixed. The repaired estimator recovered every offset on the failed pair to within 0.000004 µV of the original signal. See results/r1/repaircheck.log. The 56 Hz estimator used by the controls and the 55 Hz estimator produced identical estimates on the entire development set. An estimator-only sweep over seeds 0 to 149 found one unresolved row in 28,800 at 55 Hz, on seed 71 (repeated as a diagnostic in sweep2.log). Thus successful verification on these cohorts does not imply error-free decoding for arbitrary seeds.

Following the repair, the pair 39386092536262 and 687884106398158 passed but had a 14.35% minimum margin. The reference now applies additional curvature to its slow-band penalty so that large residuals carry greater marginal cost. The ceilings and verifier were unchanged. The new independent pair ({seed}) was drawn after this change.

### Frozen runs

Each stratum has 64 rows. The edge batch also serves as the permutation probe, keeping the small-call overhead down. The maximum 86,016 views applies separately to each quality batch. The table sums the views over both. The private copies change only the pair of quality seeds. The seven-row VJP and wire probes remain fixed between development and validation. The input order is shuffled. No cohort identifiers or fault labels enter the solution.

{runs()}

Complete shell wall time includes grader startup and the candidate process. The first run of each final cohort uses the suffix -repeat in the logs. Both runs of each cohort produced identical SHA-256 values for all 384 shuffled int16 packets and identical reported quality. Continuous margins are 100 × (1 − metric / ceiling) computed before display rounding. Resource and exact interface checks are separate.

* Dev packet digest `{packet('dev')}`
* Fresh packet digest `{packet('fresh')}`

### Developer cohort

{metric_table('dev')}

### Fresh cohort

{metric_table('fresh')}

## Reproduction and handoff

Build environment/ using the exact tag in run-r1.sh. From the private directory run `./run-r1.sh oracle dev` and `./run-r1.sh oracle fresh $(cat fresh-r1.seed)`, repeating with labels dev-repeat and fresh-repeat. For each control use its name as both arguments. Run `./run-r1.sh smoke smoke` for the export and interface test. The harness uses isolated disposable network-disabled ARM64 GPU containers, a four-GiB cgroup, two CPUs, all four two-thread environment limits, a timeout and an exit trap. Each graded run under results/r1 includes the grader JSON, reward and timing log. The final file manifest is results/r1/frozen.sha256. Earlier calibration evidence is in prelim, prelim2, prelim3, estimator56 and linear under results/r1. Use `python3 -B report-r1.py` to check these final results and regenerate the handoff. The archive replay used the original image contents before updating the public contract. Earlier B and C reports concern Round 0. The new grader extends those earlier checks and awaits independent Role B review. The public manifest and anonymity audit are in PUBLIC-HANDOFF.md.
"""
(a/'A-REPORT.md').write_text(body)
status=json.loads((a/'r0/A-STATUS.json').read_text())
status.pop("fresh_seed",None)
status.update(status='ready_for_b',round=1,real_system_mechanisms=['intermittent digital offset inference on conditioned EEG','sparse quantization under decoded amplitude and CUDA forward-view budgets','frozen two-grid local and global attention','pooled and per-regime waveform, spectral, local and neural fidelity'],wrong_controls_failed=len(controls),strong_baseline_failed_regimes=len(failures(controls[1])),oracle_checks_passed=26,decoded_edge_peak_uv=peak('dev'),fresh_seeds=list(map(int,seed.split(','))),dev_seeds=[11357611,365564680986871],oracle_runs={k:reward(k) for k in oracles},control_rewards={k:reward(k) for k in controls},r0_replay_reward=reward('replay'),headroom_pct=[min(margins),max(margins)],runtime_headroom=round(runtime,3),repeatable=True)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
