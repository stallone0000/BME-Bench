from results import *
def extrema(n):
    items=[(v['headroom_pct'],k,r) for r,axes in runs[n]['metrics'].items() for k,v in axes.items()]
    return min(items),max(items)
def limits(n):
    lo,hi=extrema(n)
    return f'{lo[0]:.3f}% ({lo[2]}, {lo[1]}) to {hi[0]:.3f}% ({hi[2]}, {hi[1]})'
slow=max(runs[n]['resources']['elapsed_sec'] for n in oracles)
peak=max(runs[n]['resources']['combined_peak_rss_mib'] for n in oracles)
def failed(n):
    return [c['id'] for c in runs[n]['cases'] if not c['passed']]
def sla(n):
    return len([k for k in failed(n) if k.startswith('sla:')])
def labels(n):
    return ', '.join(k for k,m in runs[n]['metrics']['Pooled'].items() if not m['passed'])
assert failed('standalone_bypass')==['intervention:zero_readout']
assert failed('nop')==['interface:zero_calibration_smoke']
assert 'Frozen receiver no suffix influence' in Path('audit.log').read_text()
assert Path('cleanup.log').exists()
assert Path('../PUBLIC-HANDOFF.md').read_text()==Path('handoff.md').read_text()
status=json.loads(Path('previous/A-STATUS.json').read_text())
for k in ['r0_winner_reward','r0_archived_replay_reward','dev_seed']:
    status.pop(k)
ext=[v[0] for n in oracles for v in extrema(n)]
status.update(round=2,real_system_mechanisms=[
    'frozen masked ECG and PPG patch encoder with trained channel readout',
    'causal twelve-lead reconstruction with persistent repolarization episodes and optical drift',
    'contact offsets, placement switches, recovery hysteresis and electrical outages',
    'sample-level limb conservation and six simultaneous pooled and subgroup waveform criteria'],
    wrong_controls_failed=len(controls),strong_baseline_failed_regimes=len(failures(runs[controls[1]])),
    r1_winner_reward=0.0,r1_archived_replay_reward=1.0,
    dev_seeds=[207413631,1840035716],calibration_extra_seeds=[1080148363,1327368751,710656328,3744370488,561875867],
    validation_seeds=[4248873265,2955307315,662266527,1329545331],oracle_runs=len(oracles),oracle_max_sec=slow,
    internal_runtime_factor=1170/slow,oracle_max_combined_peak_mib=peak,
    binding_headroom_pct=[min(binding),max(binding)],validation_mean_headroom_pct=[min(validation),max(validation)],subgroup_margins_above_24_pct=len([x for x in exceptions if x[3]>24]),margin_exceptions=exceptions,all_measured_headroom_pct=[min(ext),max(ext)],
    control_rewards={n:reward(n) for n in controls},recordings=1152,beats=36864,
    evidence='round2/',status='ready_for_b')
table='\n'.join(line for line in Path('acceptance.log').read_text().splitlines() if line.startswith('|')).replace('— | 0.0 |','— | — |')
report=f"""# Round 2 engineering report

**Ready for independent grading.** The unchanged archived solver reproduced every original metric, then failed {sla('r1_winner')} of 66 numerical checks on Round 2 while retaining all 14 other checks. All six controls earned 0.0. The reference earned 1.0 in each of six isolated Docker runs on linux/arm64.

{Path('narrative.md').read_text()}
## Evidence and repeatability

The archive contains an edit trajectory. The private control in a-controls/r1_winner installs the two files recovered by replaying its eight code-writing steps. SHA-256 replay checks matched. In a fresh Docker invocation the old grader returned 80/80 and all 66 original JSON metrics agreed at full precision. The installer uses the same two files with both graders. See round2/replay.log, trial.json, replay-match.log and replay-hashes.log.

Initial calibration used two independent 576-subject panels. A third panel (1080148363) passed every check but had four margins outside the requested band, spanning 14.172% to 27.698%. That panel became calibration data. The final population doubles each cell to reduce sampling variation. Initial ceilings used the three-panel mean divided by 0.805, rounded to 0.01 µV. The final grader always scores the full 1,152-subject population. Its development seeds are 207413631 and 1840035716. A first double-sized check on seeds 1327368751 and 710656328 passed every limit, with two high margins on ActiveST (25.21% for I + II and 25.44% for Brisk). This pair is also calibration data. The I + II ceiling went from 42.95 to 41.85 µV and Brisk from 41.93 to 40.75 µV. The generator and reference stayed frozen. See round2/calibration2/. A further pair (3744370488 and 561875867) passed 80/80 but had a 14.27% margin on Gradual QuietST. It joined calibration. Only this ceiling changed, from 23.81 to 24.45 µV. See round2/calibration3/changes.diff. The final snapshot and checksums were written before drawing the fresh validation seeds 4248873265 and 2955307315. The validation copy differs only in this seed tuple. Earlier limits and the third panel are retained in round2/preliminary/.

Headroom is 100 × (limit − measured error) / limit, computed without rounding. Development ranged from {limits('development-1')}. The first validation pair ranged from {limits('confirmation-1')}. The additional pair ranged from {limits('holdout-1')}. Each population's repeat matched all 66 values exactly. The maximum reference wall time was {slow:.2f} s, giving {1170/slow:.2f}× inside the internal 1,170 s budget. The highest combined reference RSS was {peak:.1f} MiB against 3,072 MiB. The headroom range applies to all numerical waveform checks. Runtime and memory are separate resource checks.

Three I + II margins on the first validation population exceeded 24%. I kept those results and all 66 limits fixed, then committed to an additional independent pair (662266527, 1329545331) before running it twice. The selection record is in holdout-plan.txt. The two independent validation populations have equal weight. Their mean margins range from {min(validation):.3f}% to {max(validation):.3f}%. For each ceiling, the highest measured error across development and both validation populations leaves {min(binding):.3f}% to {max(binding):.3f}% headroom. The 15–24% target does not hold for every individual observation. The following list includes every such exception, counting deterministic repeats once.

{chr(10).join(f'- {n}, {r}, {k} at {h:.3f}%' for n,r,k,h in exceptions)}

## Control matrix

All errors below are pooled µV. Groups count failed marginal rows out of ten, excluding the pool. The detailed 66-row comparison is in round2/metrics.csv.

| Candidate | Reward | Passed | Groups | Wave | Excursion | ActiveST | QuietST | Late | Outage | Seconds | RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{table}

- The previous winner completed every beat and passed both interventions. Its failed pooled axes were {labels('r1_winner')}.
- The strong online control missed {sla('strong_competent_baseline')} numerical checks across {len(failures(runs['strong_competent_baseline']))} marginal groups plus the pool. Its failed pooled axes were {labels('strong_competent_baseline')}.
- The continuous control fits both transient fields and background jointly without discrete episode selection. The static control fits a subject-specific ridge map from the paired calibration. Both produce full streams.
- The standalone branch independently loads the correct receiver coefficients, projects tokens and runs the complete reference estimator. It passes all accuracy checks. Only the zero-readout intervention rejects it. The untouched starter raises NotImplementedError on the interface smoke.

The full-sized winner replay began before the last Gradual QuietST change. Its original receipt is preserved with that earlier ceiling. The change affects a check that it already passed. The frozen generator, reference, receiver, worker and metric computations are byte-identical. The private Docker recheck in round2/recheck.log compares every full-precision measured error with the final limits and asserts that every pass/fail decision is unchanged. All other controls and all six final oracle runs use the final limits directly.

## Audit and delivery

The private audit checked all 66 limits, 200 single-sample perturbations, five invalid physical outputs, the full population masks, episode durations, amplitude and limb identities in all three populations. It tested permutation, fresh-instance replay and altered suffixes. The public smoke still makes one call on zeros. The nine public hashes are in PUBLIC-HANDOFF.md. A source scan found no attribution, mirror, personal or internal path markers. The payload contains only the flat numerical state. All grading used disposable offline containers, two CPUs and a 4 GiB memory cap. The dedicated tag was removed. See round2/README.md for reproduction and round2/cleanup.log for cleanup. This report concerns Role A's grader. Independent grading and any future blind solver outcome remain unverified.
"""
Path('../A-REPORT.md').write_text(report)
Path('../A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
