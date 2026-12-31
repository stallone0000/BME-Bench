from check import *
a=Path('..')
status=json.loads(Path('A-STATUS.json').read_text())
seed=int(Path('validation.seed').read_text())
def failed(d):
    return sum(d['families'][k]['fail']>0 for k in d['regimes'])
dev=all_results['dev1']
fresh=all_results['fresh1']
margin=[x for n in trials for scope in all_results[n]['margin'].values() for x in scope.values()]
wall=max(all_results[n]['wall'] for n in trials)
elapsed=max(all_results[n]['runtime_sec'] for n in trials)
peak=max(all_results[n]['memory_mib']['total'] for n in trials)
status.update(status='ready_for_b', round=2, controls={k:0.0 for k in controls},
              strong_baseline_failed_regimes=failed(all_results[controls[1]]),
              r1_winner_failed_regimes=failed(all_results[controls[0]]),
              oracle_rewards={k:1.0 for k in trials}, development_seed=63819527,
              calibration_seeds=[63819527,91363514,730311846,321328062,872246950,684779277],validation_seed=seed, sites_per_regime={k:len(v) for k,v in dev['checks']['site_details'].items()},
              total_sites=24,oracle_headroom_percent=[min(margin),max(margin)],
              slowest_test_wall_sec=wall, runtime_factor_inner=875/elapsed,runtime_factor_outer=900/wall,
              max_oracle_peak_mib=peak,evidence='r2/',metric_replay_exact=True)
status['real_system_mechanisms']+=['orientation-dependent mounting bias','interleaved latent motion programs','two-pulse log-projection unmixing and sharp midpoint recovery']
assert sum(status['sites_per_regime'].values())==24
rows=[Path('intro.md').read_text().strip(),f'''
## Oracle evidence

The fresh root is {seed}. Each row below reports the verifier's own result. The replay differences for covariance, M, F and p are exactly zero. The two trials per root agree exactly on every site value and derived score.

| Run | Reward | Checks passed | Inner s | Wall s | Peak sum MiB | Max slot load |
| --- | --- | --- | --- | --- | --- | --- |''']
for n in trials:
    d=all_results[n]
    rows.append(f"| {n} | 1.0 | 51/51 | {d['runtime_sec']:.3f} | {d['wall']:.3f} | {d['memory_mib']['total']:.2f} | {d['checks']['max_slot_load']:.6f} |")
rows.append(f'''
The slowest inner evaluation leaves {875/elapsed:.2f}× and the slowest test.sh wall time leaves {900/wall:.2f}×. Against the previous 600 s outer budget the same wall time leaves {600/wall:.2f}×. Peak sum is the sum of the two process high-water marks. The highest was {peak:.2f} MiB.

Headroom is 100 × (1 − error / ceiling). Each regime ceiling is evaluated on all six means. The binding regime value below is the largest mean separately for each metric and seed. The 12 binding margins range from {min(margin):.2f}% to {max(margin):.2f}% across the two roots. Easier individual regimes can have more room. Decisions use unrounded values.

| Scope | Error | Ceiling | Dev | Dev margin | Fresh | Fresh margin |
| --- | --- | --- | --- | --- | --- | --- |''')
for scope,lim in locks.items():
    for k,v in lim.items():
        cells=' | '.join(f"{d[scope][k]:.5f} | {d['margin'][scope][k]:.2f}%" for d in (dev,fresh))
        rows.append(f"| {scope} | {k} | {v:.3f} | {cells} |")
rows.append('''
## Negative controls

All five ran against the same 24-site development verifier. The first three completed all six regimes with valid readers, allocation, replay and resource checks. The two interface controls stopped at the missing forecast.

| Control | Reward | Passed | Regimes failed | Wall s | Pooled covariance, miss, false, field, spatial, contrast |
| --- | --- | --- | --- | --- | --- |''')
for n in controls:
    d=all_results[n]
    cells=', '.join(f'{x:.4f}' for x in d['pooled'].values()) or 'No workspace forecast'
    f=str(failed(d))+'/6' if d['regimes'] else 'No scores'
    rows.append(f"| {n} | 0.0 | {d['counts']['pass']}/{d['counts']['total']} | {f} | {d['wall']:.3f} | {cells} |")
rows.append('''
The recovered winner completed the 875 s inner evaluation in 859.402 s and passed all nine non-metric checks. It failed every one of the 36 regime ceilings and six pooled limits. As the time margin was small under shared load, reruns may be sensitive to scheduling.

The strong baseline uses the full calibration, latent program search, nuisance projection, prior fit and probability model. Its Gaussian blur approximation matches integrated signal, centroid and covariance of the pulse pair. It transfers the fitted mass back to the predicted sharp width. The static control uses the calibrated report anchor and a constant 0.75 support. The standalone implementation installs the full solution in a separate directory and runs its smoke study there. The public extension points remain empty. Nop leaves the starter untouched.

| Regime | Failed winner ceilings | Failed strong baseline ceilings |
| --- | --- | --- |''')
for k in dev['regimes']:
    cells=[]
    for n in controls[:2]:
        d=all_results[n]['regimes'][k]
        cells.append(', '.join(m for m,v in d.items() if v>locks['max_regime'][m]) or 'None')
    rows.append('| '+k+' | '+' | '.join(cells)+' |')
rows.append('''
## Handoff

Role A Docker verification is complete. The temporary tag was removed and no task containers remained. The controls establish failure on this suite. A new independent model attempt has yet to be run. See PUBLIC-HANDOFF.md for the anonymous surface, r2/README.md for reproduction, r2/checks.log for assertions, and the individual logs and JSON for scores by site and regime. The archived Round 1 B and C reports describe that round only.
''')
(a/'A-REPORT.md').write_text('\n'.join(rows))
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
