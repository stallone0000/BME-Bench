from verify import *
controls=['r1_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
oracles=sys.argv[1:]
assert oracles==['oracle4','fresh4','fresh5','fresh6']
out={}
for n in oracles+controls:
    out[n]=inspect(n,n in oracles)
proof=json.loads((here/'winner.json').read_text())
for name,sha in proof['files'].items():
    assert hashlib.sha256((a/'a-controls/r1_winner'/name).read_bytes()).hexdigest()==sha
prior=json.loads((here/'A-STATUS.json').read_text())
status={k:prior[k] for k in ('task_id','subdomain','stack','gpu_required','repo_url','commit_sha','metrics')}
status.update(status='ready_for_b',round=2,wrong_controls_failed=5,scored_pairs=60,exposure_regimes=6,
              strong_baseline_failed_regimes=len(out[controls[1]][2]),
              r1_reproduction_reward=1.,r1_winner_reward=0.,oracle_dev_reward=1.,oracle_fresh_reward=1.,
              sla_cells=42,runs={},real_system_mechanisms=['Multi-resolution CUDA image differentials','Matrix-tissue relative transport','Progressive affine detector calibration','Spatially dependent corrupted tracer links','Bidirectional discrete orientation and strain'])
report=(here/'notes.md').read_text()+'\n'+(here/'freeze.md').read_text()
report+='''

## Final Docker results

All controls passed the interface, topology, identity, replay and resource checks. Their failures come from the scored measurements. The last column counts acquisition regimes with at least one failed ceiling, excluding the pooled test.

| Run | Reward | Checks passed | Wall s | 480 s / wall | Peak RSS GiB | CUDA GiB | Failed regimes |
|---|---:|---:|---:|---:|---:|---:|---:|
'''
for n,(r,m,f) in out.items():
    status['runs'][n]={'reward':r['reward'],'elapsed_sec':r['wall_sec'],'checks':r['counts'],'headroom_x':round(480/r['wall_sec'],3),'failed_regimes':f,'evidence':f'r2/{n}/results.json'}
    if n in oracles:
        status['runs'][n]['margin_range_pct']=[min(m.values()),max(m.values())]
    report+=f"| {n} | {r['reward']} | {r['counts']['pass']}/113 | {r['wall_sec']:.3f} | {480/r['wall_sec']:.2f}× | {r['peak_rss_gib']} | {r['peak_cuda_gib']} | {len(f)} |\n"
def scores(n):
    return {c['name'][4:]:c['value'] for c in out[n][0]['cases'] if 'value' in c}
from statistics import mean
assert scores('oracle4')=={c['name'][4:]:c['value'] for c in json.loads((here/'oracle3/results.json').read_text())['cases'] if 'value' in c}
average={k:mean(out[n][1][k] for n in oracles[1:]) for k in out['oracle4'][1]}
assert 15<=min(average.values())<=max(average.values())<=24
status.update(validation_mean_headroom_pct=[min(average.values()),max(average.values())],
              runtime_headroom_min_x=min(480/out[n][0]['wall_sec'] for n in oracles),
              dev_margin_range_pct=status['runs']['oracle4']['margin_range_pct'],
              last_holdout_margin_range_pct=status['runs']['fresh6']['margin_range_pct'],
              all_individual_panels_in_margin_band=False,
              heldout_pairs=180,verified_controls=controls,cleanup='r2/cleanup.log')
report+='\n### Headroom across new acquisitions\n\n'
report+=f"All 42 individual cells met the 15–24% design target in development and on the last fresh panel. Over all 180 held-out pairs the 42 margins ranged from {min(average.values()):.2f}% to {max(average.values()):.2f}%. Each held-out panel independently passed all contract gates. The margin target did not hold in every individual panel. All the runs are included below.\n\n"
for n in oracles:
    r,m,f=out[n]
    exc={k:round(v,4) for k,v in m.items() if not 15<=v<=24}
    status['runs'][n]['margin_exceptions_pct']=exc
    report+=f"* {n} ranged from {min(m.values()):.2f}% to {max(m.values()):.2f}%."
    if exc:
        report+=" Outside the target band were "+", ".join(f"{k} ({v:.2f}%)" for k,v in exc.items())+"."
    report+="\n"
report+="\nAll 42 unrounded dev scores reproduced exactly across oracle3 and oracle4. Fresh-instance reverse replays had zero maximum difference. The starter and reference both passed the smoke. Analytic tests checked detector interpolation, volume, strain, confidence and the normalized cycle. Across development, true corner ratios ranged from 0.6726 to 1.8529 and the fraction of genuine links from 0.5765 to 0.6975. See `r2/smoke/run.log`. The Docker tag was removed after verification.\n"

report+='''
### Pooled scores

| Run | A | B | C | D | E | F |
|---|---:|---:|---:|---:|---:|---:|
'''
for n in ['Limit']+list(out):
    row=limits['pooled'].values() if n=='Limit' else [scores(n)['pooled_'+k] for k in 'ABCDEF']
    report+='| '+n+' | '+' | '.join(f'{x:.7f}' for x in row)+' |\n'
report+='''
### Failed measurements by exposure

| Control | Pooled | Low slip | High slip | Strong attenuation | Mild attenuation | High precision | Low precision |
|---|---|---|---|---|---|---|---|
'''
for n in controls:
    m=out[n][1]
    report+='| '+n+' | '+' | '.join(''.join(k for k in 'ABCDEF' if m[s+'_'+k]<0) or '—' for s in limits)+' |\n'
report+='\nHeadroom is 100 × (1 − unrounded score / ceiling). Each cell below gives the score and percentage margin. All continuous measurements are upper bounds. Hardware budgets and hard per-call invariants are separate.\n'
for n in oracles:
    report+='\n### '+n+'\n\n| Scope | A | B | C | D | E | F |\n|---|---:|---:|---:|---:|---:|---:|\n'
    for scope in limits:
        row=[scope+'_'+k for k in 'ABCDEF']
        report+='| '+scope+' | '+' | '.join(f'{scores(n)[k]:.7f} ({out[n][1][k]:.2f}%)' for k in row)+' |\n'
status['sha256']={str(p.relative_to(t)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(t.rglob('*')) if p.is_file()}
(a/'A-REPORT.md').write_text(report)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
print(report.split('## Final Docker results')[-1][:1300])
