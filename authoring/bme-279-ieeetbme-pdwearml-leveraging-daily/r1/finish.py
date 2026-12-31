from verify_release import *
from subprocess import run as execute
execute([sys.executable, '-B','verify_release.py'],check=True)
execute(['sha256sum','-c','freeze.sha256'],check=True)
report=Path('report.md').read_text()
runs=[r+s for r in suites for s in ('','_repeat')]
def control_name(r):
    return "r0_winner" if r=="release_winner" else r.removeprefix("release_")
def table(header,data):
    return '\n'.join('| '+' | '.join(map(str,line))+' |' for line in [header,['---']*len(header)]+data)+'\n'
def line(r):
    d=result(r)
    perf=['—']*5 if r=='release_nop' else [f'{x:.6f}' for x in rows(r)[0]]
    return [(control_name(r) if r in controls else r),d['reward'],str(d['counts']['pass'])+'/'+str(d['counts']['total']),len(regimes(r)) if r!='release_nop' else '—',*perf,f"{d['elapsed_sec']:.2f}",f"{d['cases'][-1]['metrics']['total_rss_mib']:.1f}"]
report+='\n'+table(['Run','Reward','Checks passed','Regimes failed',*'EQACP','s','MiB'],[line(r) for r in runs+controls])
report+='''\n## Margin audit

Each cell reports the measured error in m/s² followed by 100 × (1 − error / limit). Each row contains five independent decisions. The oracle repeats have identical numeric readouts. The verifier additionally requires cross-process and intervening-call agreement to absolute tolerance 1e-12.\n\n'''
labels=['Pooled','Regrip','Interruption','Contact','Combined']
report+=table(['Suite','Set',*'EQACP'],[[suite,labels[i],*[f'{v:.6f} ({h:.2f}%)' for v,h in zip(values,margin)]] for suite in runs[::2] for i,(values,margin) in enumerate(zip(rows(suite),audit(suite)))])
sec=max(result(r)['elapsed_sec'] for r in runs)
rss=max(result(r)['cases'][-1]['metrics']['total_rss_mib'] for r in runs)
norm=max(result(r)['cases'][-2]['metrics']['max_norm'] for r in runs)
hr=sum([sum(audit(r),[]) for r in suites],[])
seed=int(Path('fresh_seed').read_text())
scores,vm=combined()
aggregate=sum(audit('release_dev')+vm,[])
report+='\n'+table(['Validation','Set',*'EQACP'],[['All held-out windows',labels[i],*[f'{v:.6f} ({h:.2f}%)' for v,h in zip(values,margin)]] for i,(values,margin) in enumerate(zip(scores,vm))])
departures=[f'{r} {labels[i]} {k} {v:.3f}%' for r in heldout for i,row in enumerate(audit(r)) for k,v in zip('EQACP',row) if not 15<=v<=24]

report+=f'''
The 25 development and 25 combined validation margins span {min(aggregate):.3f}% to {max(aggregate):.3f}%. All three validation workloads separately passed the full binary verifier. The aggregate weights each readout by eligible window count. We kept the first fresh result and fixed two additional draws together after its regripping Q margin exceeded 24%. No release files changed. Individual exceptions to the 15–24% target were {", ".join(departures)}.

The 100 individual release margins including development span {min(hr):.3f}% to {max(hr):.3f}%. The maximum sample norm was {norm:.4f} m/s² against 2.0 ({100*(1-norm/2):.2f}% margin). Worst peak RSS was {rss:.2f} MiB against 304 ({100*(1-rss/304):.2f}% margin). The slowest oracle verifier took {sec:.2f} s, giving {900/sec:.2f}× against 900 s.

## Calibration record

The initial pilot of 128 triplets per regime passed the binary reward on its development and test draws. Quiet leakage had only 9.0% margin in one regime. Both pilot draws became development data for the expanded 256-triplet regimes. The subsequent calibration run in r1/expanded exposed 13.48% margin for quiet leakage during interruptions. The corresponding ceiling changed from 0.0224 to 0.0231. With that limit fixed, the next draw in r1/gate exposed 13.44% margin there. The oracle now uses a slightly higher gate floor to reduce leakage. These preliminary runs are excluded from the final validation claim. Settings are fixed across all people, rates and regimes.

The gate was frozen at this point. Four subsequent calibration suites with bases 127900000, 2227117942, 2506359633 and 3574114140 exposed quiet margins up to 25.34% and an active margin of 14.89%. We reduced three quiet ceilings and raised two active ceilings. r1/tight.py records the changes. The pooled limits, sources and reconstruction stayed fixed. r1/verify_release.py recomputes every margin from the four archived workloads with the release table. Those 100 calibration measurements span 15.81–23.55%. All calibration data are separate from the three final validation draws.

Development starts at seed base 127900000. The independent validation bases are {seed}, 7050578275 and 8003778335. The expanded verifier uses two disjoint 128-subject blocks per regime, alternating 100 and 200 Hz within each block. Each of r1/validation, r1/holdout2 and r1/holdout3 differs from the release only in the base. The tests, solution and public files were hashed before the new draw. Repetition checks determinism on those exact workloads. Margins on finite simulations cannot guarantee the same margins on arbitrary future draws.

## Reproduction

Run r1/reproduce from the authoring directory. It builds the required ARM64 tag, checks the replay and readouts, executes the complete main-container test script for all four oracle pairs and the five controls, checks results and removes the image. All runs use two CPU cores, four thread environment variables set to two, automatic removal, a named cleanup trap, no network and the task memory allocation. These are direct Docker runs. Independent blind verification is left to Role B.

Evidence lives under r1/<run>/results.json, reward.txt and run.log. Control evidence directories use the release_ prefix. The r0_winner evidence directory is release_winner. The exact controls live under a-controls/. The private validation script is r1/verify_release.py. The original trial, historical reviews and the archived easy task remain separate.
'''
(a/'A-REPORT.md').write_text(report)
status=json.loads(Path('old/A-STATUS.json').read_text())
status.pop('overtone_tracker_failed_regimes_on_multiple_axes',None)
status.update(status='ready_for_b',round=1,strong_baseline_failed_regimes=4,
              real_system_mechanisms=['Calibrated 100/200 Hz wrist signal processing and activity fusion','Rotating contact load, harmonic fades and independent tremor drift','Signed reconstruction with quiet, active, transition and axis-resolved feature constraints'],
              hidden_regimes=4,triplets=1024,readout_limits=25,
              oracle_rewards={r:result(r)['reward'] for r in runs},
              control_rewards={(control_name(r) if r in controls else r):result(r)['reward'] for r in controls},
              r0_winner_failed_regimes=4,min_margin_pct=min(hr),max_margin_pct=max(hr),
              runtime_headroom=900/sec,peak_rss_mib=rss,validation_seed_bases=[seed,7050578275,8003778335],individual_margin_exceptions=departures,dev_and_combined_margin_pct=[min(aggregate),max(aggregate)],evidence='r1/')
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
