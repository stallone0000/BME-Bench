from verify import *
seed=read(a/'seed_spec.json')
ref=read(a/'repair/A-STATUS.json')
suites={'Dev':'dev1','Fresh':'fresh1','Stress':'stress1'}
def binding(n):
    return {m:min(row[m] for row in margin(n).values()) for m in limits['Pooled']}
def extrema(n):
    return [min(binding(n).values()),max(binding(n).values())]
def worst(field):
    return max(runs[k]['budgets'][field] for k in oracles)
def num(name,field):
    return runs[name]['budgets'][field]
wall=max(runs[k]['wall'] for k in oracles)
peak=max(runs[k]['peak'] for k in oracles)
def failures(d):
    return {k:[m for m in row if d['metrics'][k][m]>row[m]] for k,row in limits.items()}
status={k:ref[k] for k in ('task_id','subdomain','stack','gpu_required','repo_url','commit_sha','platform','round','real_system_mechanisms')}
for n in suites.values():
    assert min(binding(n).values())>=15 and max(binding(n).values())<=24
    assert max(bounds(n))<28 and sum(18<=v<=24 for v in binding(n).values())>=4
    assert all(18<=v<=24 for v in margin(n)['Pooled'].values())
status.update(status='ready_for_b',repair='pilot erasure and stepped contact replacement',wrong_controls_failed=len(controls),
              strong_baseline_failed_regimes=sum(bool(v) for k,v in failures(strong).items() if k!='Pooled'),
              controls={k:{'reward':runs[n]['reward'],'checks':runs[n]['counts'],'failed_axes':failures(runs[n]) if n!='final-bypass' else 'prefix mismatch'} for k,n in controls.items()},
              oracle={'reward':1.0,'original_verifier_reward':runs['frozen']['reward'],'final_runs':len(oracles),
                      'checks_per_run':45,'deterministic':True,'max_replay_diff':0.0,'validation_reward':1.0,
                      'binding_margin_pct':{k:binding(n) for k,n in suites.items()},
                      'all_30_margin_range_pct':{k:bounds(n) for k,n in suites.items()},
                      'worst_prepare_sec':worst('total_prepare_sec'),'worst_wall_sec':wall,'wall_headroom_x':600/wall,
                      'worst_combined_peak_rss_mib':worst('combined_peak_rss_mib'),'cgroup_peak_mib':peak},
              contract_sha256=sha(t/'environment/CONTRACT.md'),evidence='results/repair',image_tag='bmebench-a-'+a.name+':dev')
lines=[]
out=lines.append
out('''# Role A repair verification for Round 2

The original independent verifier now awards **1.0 on 45/45 checks**. Before the repair, four motion limits failed. The updated verifier differs only in 27 stricter RMS ceilings, also published in the contract. Three reconstruction limits are unchanged. The source of the original verifier and the prior handoff are preserved under `repair/`.

## Signal path and defect

A complete replacement can have ordinary 54–97 Hz power. A single step also leaks energy into pilot bins. The estimator now requires more than one sample transition, plausible off-band power and positive matched amplitude on the electrode’s own pilot code. Adjacent contacts have orthogonal codes. At the lowest gain and strongest bridge the noiseless own-code fraction is exp(−1) × 0.64 ≈ 0.235. The detector allows a noisy response down to 0.12. The resulting mask gates both bridge inference and spatial fitting. The strong control received the identical detector.

The private regression covers all 199 interior step positions, 16 contacts and eight signed levels from 25 to 110 µV in magnitude. Power alone admitted 12,736 of 25,472 stepped rows. The repaired mask admitted zero, also rejecting all 3,184 flat rows and 3,184 high-amplitude broadband replacements. At 2 µV noise it retained 16,384/16,384 nominal contacts and 15,981/16,384 contacts with minimum gain and six maximal bridges. This is statistical detection. It accepted 460/16,384 pure noise rows of nominal amplifier variance without telemetry. See `results/repair/trace.log`.

After contact screening the adapter fits both bands against moving bridges, gains, individual cortical and interference fields and common pickup. It profiles posture, uses calibration subjects to separate cohort response from private tilt, and conditions the response and resting profile together. The repair uses heavier tails for the paired-band likelihood, adjusts activity-dependent covariance and applies smooth shrinkage near rest to avoid false quiet excursions. Compensation for strong suppressions and filter lag helps preserve focal changes. Only the input arrays enter this computation. See `architecture.md` and `PROVENANCE.md`.

The 11,656-byte prefix and independent CPU decoder are unchanged. Hooks on a separate 48-query motion run recorded four Gaussian layer calls in static, dynamic, static, dynamic order and 16 transitions per dynamic layer. With identical submitted arrays, disabling the counterpart gates raised reconstruction RMS from 0.050164 to 0.327375. The physical hard bounds, deployment path and scoring are enforced separately from the editable code. This synthetic research instrument has no clinical endpoint.

## Docker verification

The ARM64 image used the specified CPU base, default root, no network, two CPUs, all four thread caps at two, and a 3 GiB memory and swap cap. Each invocation used a new container and the installer or untouched starter followed by smoke and the real test entrypoint. The original run used the exact six verifier files listed in the independent report. The final generator, worker, decoder, prefix and shell entrypoint match those files. Only the ceiling dictionary changed in the Python grader.

| Run | Reward | Passed | Prepare s | Replay s | Full wall s | Combined MiB | Cgroup peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|''')
for n,d in runs.items():
    b=d['budgets']
    out(f"| {n} | {d['reward']} | {d['counts']['pass']}/45 | {b['total_prepare_sec']:.2f} | {b['replay_elapsed_sec']:.2f} | {d['wall']:.2f} | {b['combined_peak_rss_mib']:.1f} | {d['peak']:.1f} |")
out(f"""
All six final oracle runs passed the 6 integrity, 3 replay and 6 budget checks. Outputs were finite and in range, including all decoded physical bounds. The workspace stayed unchanged and the workers wrote no stdout. Each replay had zero maximum difference across the three arrays. Each pair reproduced all 30 full-precision scores and the 12 cohort metric records exactly. The longest verification took {wall:.2f} s, giving {600/wall:.2f}× timeout headroom. The longest request took {max(x['wall_sec'] for n in oracles for x in runs[n]['cohorts']):.2f} s.

## Wrong controls

The untouched starter predicts zeros. The standalone adapter replaces the local decoder with direct inversion and fails the prefix check before scoring. The static baseline uses nominal maps and reciprocal gains. The strong baseline fits the pilot, bridge graph, gains, reference and bursts, estimates drifting projections by local multivariate ridge, filters paired contrast by temporal medians and conditions the calibrated posterior. It passes the 15 non-RMS checks. The table counts failed axes out of six per scope.

| Control | Reward | Pooled | Wet | Motion | Overlap | Rapid |
|---|---:|---:|---:|---:|---:|---:|""")
for k,n in controls.items():
    out('| '+k+' | 0.0 | '+(' | '.join(str(len(l)) for l in failures(runs[n]).values()) if n!='final-bypass' else 'skipped | skipped | skipped | skipped | skipped')+' |')
out('''
## Calibration and unseen seeds

Dev uses the 12 original independent cohorts, each with 96 calibration and 512 disjoint query subjects. Dev was used to improve the estimator and set limits. The pilot-only diagnostic had only 9.0% pooled quiet and 13.0% pooled reconstruction headroom. The final estimator at the original limits left up to 39.75% headroom. For each axis and scope the published ceiling is the smaller of the old ceiling and the dev error divided by 0.79, rounded to four decimals. There was no relaxation.

Fresh and Stress are separate 12-cohort suites. Each changes only the seed column in a container-local generator copy. Fresh was drawn after the final manifest was recorded. Stress was added to quantify variability after the first holdout. No settings were changed between them and neither was discarded. The original development seeds, both private seed lists, raw results and repeat receipts remain available. The independent grader pools selected scalar squared errors before the square root and takes the maximum of three cohort RMS values per regime. Headroom is 100 × (1 − RMS / ceiling). The binding margin for an axis is its smallest headroom across the five required comparisons.

| Axis | Dev binding | Fresh binding | Stress binding |
|---|---:|---:|---:|''')
for m in limits['Pooled']:
    out('| '+m+' | '+' | '.join(f'{binding(n)[m]:.2f}%' for n in suites.values())+' |')
out('''
Across both independent draws all six binding margins stay within 15%–24%. Four binding axes on each draw also reach the narrower 18%–24% target. Each of the 12 pooled comparisons is in that narrower band. The lower margins on Fresh are rapid subject (16.22%) and overlap lateralization (17.66%). On Stress they are rapid subject (15.51%) and rapid quiet (17.92%). These are point estimates on the recorded draws. The margin on a new generator is not guaranteed.

The loosest individual comparison is Fresh rapid suppression at 27.24%. Other nonbinding checks above 24% are Fresh wet quiet, rapid lateralization and rapid reconstruction, plus Stress motion suppression and motion subject. All remain below 28%. No recalibration used the holdout results.

All 30 checks are shown below, including nonbinding comparisons. Values are rounded for display only. The original motion results use the original limits and are reported separately in the independent report.

| Scope and axis | Limit | Dev RMS | Margin | Fresh RMS | Margin | Stress RMS | Margin | Strong RMS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|''')
for scope,row in limits.items():
    for m,v in row.items():
        cells=[f"{runs[n]['metrics'][scope][m]:.6f} | {margin(n)[scope][m]:.2f}%" for n in suites.values()]
        out(f"| {scope} {m} | {v:.4f} | "+' | '.join(cells)+f" | {strong['metrics'][scope][m]:.6f} |")
out('''
## Reproduction and hygiene

Run `repair/recheck` from this directory for a new Docker replay. Run `python3 -B repair/verify.py` to audit the existing results. The relevant run directories under `results/repair/` are named in the timing table. The manifest files are `final.sha256` and `controls.sha256`. Development experiments and previous rounds are excluded from the final counts. A live edit to the private launcher caused a redundant host copy to fail after Docker had already saved three receipts. The initial receipts are in `first-receipts/`. The table uses clean replays of those three runs with identical scores.

The contract fixes 200 Hz sample times, window order, boundary conventions, pilot phase, reference amplitudes, units, sign and feature order, recurrence reset, calibration separation, inclusive intervals, strict selection predicates, scalar pooling, worst-cohort reduction, numerical promotion and every threshold. There is no tie-dependent selection. The single tiny smoke checks interface and finiteness. Source extraction, license, Harbor schema, anonymous identifiers and hashes were verified with `audit.py`. Only the contract changed among public files.''')
(a/'A-REPORT.md').write_text('\n'.join(lines)+'\n')
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
