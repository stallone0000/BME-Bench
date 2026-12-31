from pathlib import Path
import json
here=Path(__file__).resolve().parent
a=here.parent
d=json.loads((here/'evidence.json').read_text())
seed=int((here/'validation_seed').read_text())
axes='FMCESU'
oracles=['oracle','repeat','fresh','fresh_repeat']
ctrl=[k for k in d if k not in oracles]
times=[d[k]['wall_sec'] for k in oracles]
worst=600/max(times)
margin=480/max(d[k]['timing']['scored_batch']['elapsed_sec'] for k in oracles)
probe=90/max(d[k]['timing']['probes']['elapsed_sec'] for k in oracles)
binding=[v for k in oracles for row in (d[k]['worst_regime_pct'],d[k]['headroom_pct']['pooled']) for v in row.values()]
allvals=[v for k in oracles for row in d[k]['headroom_pct'].values() for v in row.values()]
def span(lst):
    return [min(lst),max(lst)]
def grid(rows,fmt):
    lines=['| Population | F | M | C | E | S | U |','|---|---:|---:|---:|---:|---:|---:|']
    for name,row in rows.items():
        lines.append('| '+name.replace('_',' ')+' | '+' | '.join(format(row[k],fmt) for k in axes)+' |')
    return '\n'.join(lines)
report=(here/'report.md').read_text()
for name,title,base in [('oracle','Development',2538000),('fresh','Fresh validation',seed)]:
    report+=f'\n### {title} with base {base}\n\nHeadroom in percent\n\n'+grid(d[name]['headroom_pct'],'.3f')+'\n'
report+=f'''
Each repeat reproduced all 42 unrounded losses exactly. Across development and fresh validation the binding range is {min(binding):.3f}% to {max(binding):.3f}%. All margins lie between {min(allvals):.3f}% and {max(allvals):.3f}%.

## Docker results

The image was built from the public environment for ARM64. Each disposable container used two CPUs, four 2-thread environment caps, no network and a 4 GiB memory limit. Every candidate went through the same grader. The runner timed the complete verification including workload generation and instrument evaluation.

| Candidate | Reward | Passed of 52 | Failed regimes | Wall s | Probes s | Batch s | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
'''
for case,row in d.items():
    p,b=[row['timing'][k] for k in ['probes','scored_batch']]
    report+=f"| `{case}` | {row['reward']:.1f} | {row['checks']['pass']} | {len(row['failed_regimes'])} | {row['wall_sec']:.2f} | {p['elapsed_sec']:.2f} | {b['elapsed_sec']:.2f} | {max(p['rss_mib'],b['rss_mib']):.2f} |\n"
report+=f'''
Worst reference runtime factors were {worst:.2f}× overall, {margin:.2f}× for the scored process and {probe:.2f}× for probes.

### Pooled losses

'''
report+=grid({k:v['metrics']['pooled'] for k,v in d.items() if v['metrics'] and k not in ['repeat','fresh_repeat']},'.6f')
report+='''
 
### Rejection evidence

* `r1_winner` completed the driver and passed every structural and resource check. All six populations rejected its estimates.
* `strong_competent_baseline` is a two-stage receiver. It fits two reference templates from packet regressions and clustering over the entire recording followed by one contact-weighted calibration pass. It holds those templates fixed during reconstruction while continuing to update packet assignments, channel sensitivities, offsets, gains, contact smoothing and cortical paths.
* `common_sensitivity` retains the two-path classifier and regression, joint gain and timing search, Markov inference, AR smoother and uncertainty propagation. It uses the prior mean sensitivity 0.9 for every electrode. It passed all pooled limits and failed only on slow motion. This extra near-pass control shows why both sets of ceilings matter. It does not meet the four-regime rejection criterion for the two-stage baseline.
* `fixed_route` learns per-channel sensitivity with one reference profile. `decoupled_or_static` solves a masked ridge inverse with an average lead, stationary contact probabilities and repeated estimates.
* `point` keeps the full reconstruction and repeats it eight times. This isolates nonlinear prediction under uncertainty.
* `standalone_bypass` uses the full reference estimator in a standalone batch converter. It produces identical metrics and loses only on the frozen driver requirement. `nop` leaves the supplied stubs unchanged and produces no valid recordings.

| Control | Failed limits by population in contract order | Failed pooled limits |
|---|---|---|
'''
for k in ctrl:
    raw=json.loads((here/f'final/{k}.json').read_text())
    def failed(key):
        return ''.join(c['name'][-1] for c in raw['cases'] if c['family']==key and not c['passed']) or 'none'
    report+='| `'+k+'` | '+', '.join(failed('regime_'+r) for r in d['oracle']['metrics'] if r!='pooled')+' | '+failed('pooled_sla')+' |\n'
report+='''
The no-op's unavailable limits count as failed. Full precision results are in `r2/final/*.json`. Run `python3 r2/check.py` from the private authoring folder to recompute the assertions and `r2/evidence.json`. The private runner supports `./run build`, `./run r1_winner old`, `./run oracle`, `./run oracle "$(cat r2/validation_seed)"` and `./run CONTROL_NAME`. Run `r2/audit` for the independent acquisition checks. Preserve the freeze and validation seed when replaying.
 
The Round 2 image was removed after verification. The filtered container list was empty. See `r2/cleanup.log`.
'''
(a/'A-REPORT.md').write_text(report)
s=json.loads((a/'r1/A-STATUS.json').read_text())
s.pop('r0_winner_reward',None)
s['real_system_mechanisms'] += ['bank-local switching between two unlogged reference paths','contact-dependent motion coupling with unknown channel sensitivities','correlated telemetry fragment erasures','retrospective onset monitoring']
s.update(status='ready_for_b',round=2,wrong_controls_failed=len(ctrl),strong_baseline_failed_regimes=len(d['strong_competent_baseline']['failed_regimes']),r1_winner_reward=d['r1_winner']['reward'],r1_archive_replay=1.0,validation_seed=seed,dev_seed=2538000,checks=52,evidence='r2/evidence.json',oracle_dev=d['oracle']['reward'],oracle_repeat=d['repeat']['reward'],oracle_fresh=d['fresh']['reward'],oracle_fresh_repeat=d['fresh_repeat']['reward'],verifier_runtime_margin=round(worst,3),receiver_runtime_margin=round(margin,3),probe_runtime_margin=round(probe,3),control_rewards={k:d[k]['reward'] for k in ctrl},binding_headroom_pct=span(binding),all_headroom_pct=span(allvals),frozen='r2/frozen.sha256')
(a/'A-STATUS.json').write_text(json.dumps(s,indent=2)+'\n')
