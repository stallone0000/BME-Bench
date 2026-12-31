from pathlib import Path
import json
h=Path(__file__).resolve().parent
a=h.parent
rows=json.loads((h/'evidence.json').read_text())
seed=(h/'validation_seed').read_text().strip()
d=rows['oracle']
v=rows['val-'+seed]
def pct(x):
    return f'{x:.2f}%'
def cells(vals):
    return ' | '.join(vals)+' |\n'
def table(title):
    return f'\n| {title} | F | M | C | E | S | U |\n|---|---:|---:|---:|---:|---:|---:|\n'
text=(h/'report.md').read_text()
for label,run in [('Development, base 810000',d),('Fresh validation, base '+seed,v)]:
    text+='\n### '+label+'\n'+table('Headroom')
    for name,values in run['margins'].items():
        text+='| '+name+' | '+cells(map(pct,values.values()))
    text+='| Tightest individual | '+cells(map(pct,run['worst'].values()))
text+='\n## Docker verification\n\n| Receiver | Reward | Checks | Regimes missed | Batch seconds | Total seconds | Peak RSS MiB |\n|---|---:|---:|---:|---:|---:|---:|\n'
for label,row in rows.items():
    r=row['receiver']
    fails=str(len(row['failed_regimes'])) if row['pooled'] else 'no output'
    text+=f"| {label} | {row['reward']} | {row['checks']['pass']}/{row['checks']['total']} | {fails} | {r['receive_elapsed_sec']:.2f} | {row['wall']:.2f} | {r['peak_rss_mib']:.1f} |\n"
text+=table('Pooled losses')
for label,row in rows.items():
    if row['pooled']: text+='| '+label+' | '+cells(f'{x:.6f}' for x in row['pooled'].values())
best=[rows[k] for k in list(rows)[:3]]
wall=max(r['wall'] for r in best)
batch=max(r['receiver']['receive_elapsed_sec'] for r in best)
text+=f'''
The two development runs matched exactly across pooled losses and all individual scores. The slowest oracle took {wall:.2f} s end to end ({600/wall:.2f}× time margin). The slowest receiver took {batch:.2f} s ({480/batch:.2f}×). Both smoke runs returned the expected instrument shapes. Raw JSON and timings are in r1/final. The development and fresh results are finite-sample evidence. They do not guarantee the same margins for every possible hidden population.

* The archived winner and strong baseline completed normally with valid output. Both failed all six regimes. The strong baseline keeps the complete clock and range search, contact inference, temporal smoothing and uncertainty propagation. It uses a single available-pair PCA estimate of reference coupling instead of updating it conditionally. This is a practical one-pass calibration strategy.
* The static estimate uses a masked, prior-averaged lead and ridge inversion. It reports the contact prior. The standalone converter runs the same mathematical estimator as the oracle outside the class. It matches the oracle's pooled losses but fails the frozen driver and class interface checks. The untouched starter raises NotImplementedError. The extra point control repeats the recovered mean eight times and isolates the need for propagation.
* To reproduce from this authoring directory, run `./run build`, `r1/validate.sh oracle repeat val-{seed} r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop point` and `python3 r1/check.py`. The wrapper pins two CPUs and all four thread limits, disables networking, uses --rm and cleans up on interruption. Remove only `bmebench-a-{a.name}:r1` when finished. The private full-task hashes in r1/frozen.sha256 include tests and oracle. The public handoff lists only the seven agent-visible files.

## Disposition

Ready for independent Role B review. The active task, anonymous public handoff and final evidence refer to Round 1.
'''
(a/'A-REPORT.md').write_text(text)
s=json.loads((a/'A-STATUS.json').read_text())
s.update(status='ready_for_b',round=1,wrong_controls_failed=len(rows)-3,strong_baseline_failed_regimes=len(rows['strong_competent_baseline']['failed_regimes']),r0_winner_reward=rows['r0_winner']['reward'],oracle_dev=d['reward'],oracle_fresh=v['reward'],validation_seed=int(seed),checks=d['checks']['total'],verifier_runtime_margin=round(600/wall,2),receiver_runtime_margin=round(480/batch,2),evidence='r1/evidence.json')
binding = [x for r in (d,v) for group in (r['margins']['pooled'],r['worst']) for x in group.values()]
all_bounds = [x for r in (d,v) for group in r['margins'].values() for x in group.values()]
s.update(dev_seed=810000, scored_recordings=60, regimes=6, oracle_repeat=rows['repeat']['reward'],
         binding_headroom_pct=[min(binding),max(binding)],all_headroom_pct=[min(all_bounds),max(all_bounds)],
         control_rewards={name:record['reward'] for name,record in list(rows.items())[3:]})
s['real_system_mechanisms']=list(dict.fromkeys(s['real_system_mechanisms']+['unlogged gain switching with input-referred noise','colored bank reference pickup with unknown electrode sensitivities']))
(a/'A-STATUS.json').write_text(json.dumps(s,indent=2)+'\n')
