from confirm import receipt,root,axes,names
import re, json
a=root.parent
old=json.loads((root/'historical/A-STATUS.json').read_text())
controls=['r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
oracles=['dev-oracle','validation-oracle','repeat-oracle','repeat-validation-oracle']
out=[]
def line(s=''):
    out.append(s+'\n')
line('## Final Docker receipts\n')
line('| Run | Passed / 191 | Failed regimes | Reward | Verifier seconds | Child peak KiB | Container peak MiB |')
line('|---|---:|---:|---:|---:|---:|---:|')
margins=[]
times=[]
receipts={}
for run in oracles+['dev-'+c for c in controls]:
    doc,scores=receipt(run)
    log=(root/run/'run.log').read_text()
    elapsed=float(re.search('verifier_s ([0-9.]+)',log)[1])
    memory=float(re.search('cgroup_peak_bytes ([0-9]+)',log)[1])/2**20
    failed=sum(not doc['families'][name] for name in names)
    reward=float((root/run/'reward.txt').read_text())
    assert reward==float(run in oracles)
    if run in ("dev-r0_winner","dev-strong_competent_baseline"):
        assert doc["counts"]["pass"]==161 and all(c["value"] is not None and not c["passed"] for c in scores.values())
        assert all(c["passed"] for c in doc["cases"] if "metrics" in c)
    if run in oracles:
        times.append(elapsed)
        assert 'Interface OK' in log and failed==0
        margins.extend(100*(1-c['value']/c['limit']) for c in scores.values())
        sep=min(c['bounds'][1] for c in doc['cases'] if c.get('bounds'))
        assert 15<=100*(sep/450-1)<=24
    else:
        assert failed==4
    line(f"| {run} | {doc['counts']['pass']} | {failed} | {reward} | {elapsed:.3f} | {doc['peak_kib']} | {memory:.2f} |")
    receipts[run]=doc,scores
for first,repeat in zip(oracles[:2],oracles[2:]):
    assert receipts[first][0]['cases']==receipts[repeat][0]['cases']
assert min(margins)>=15 and max(margins)<=24,(min(margins),max(margins))
assert max(times)*4<=580,times
line()
line(f"Both repeats reproduced all session metrics and checks exactly. Across both seeds the 30 accuracy limits leave {min(margins):.3f}% to {max(margins):.3f}% headroom. The slowest final oracle run gives {600/max(times):.2f}× against 600 s and {580/max(times):.2f}× against the 580 s watchdog. Child peak comes from wait4. The container column comes from cgroup memory.peak.")
line()
line('## Accuracy and separation\n')
line('Errors are in ms for R, RR and T, mV for wave and cycle, and fractions for peak. Means use the unrounded session errors. Headroom is 100 × (1 − error / limit).\n')
line('| Regime | Axis | Limit | Dev | Margin | Fresh | Margin | Strong | Winner |')
line('|---|---|---:|---:|---:|---:|---:|---:|---:|')
for name in names+['pooled']:
    for axis in axes:
        values=[receipts[r][1][name,axis]['value'] for r in oracles[:2]+['dev-strong_competent_baseline','dev-r0_winner']]
        x,y,strong,winner=values
        lim=receipts[oracles[0]][1][name,axis]['limit']
        w='incomplete' if winner is None else f'{winner:.8g}'
        line(f'| {name} | {axis} | {lim:g} | {x:.8g} | {100*(1-x/lim):.3f}% | {y:.8g} | {100*(1-y/lim):.3f}% | {strong:.8g} | {w} |')
line()
line('| Run | Scored sessions | Largest absolute R error (ms) | Minimum RR (ms) | Largest peak deviation |')
line('|---|---:|---:|---:|---:|')
for r in oracles[:2]+['dev-'+c for c in controls[:3]]:
    rows=[c['bounds'] for c in receipts[r][0]['cases'] if c.get('bounds')]
    if rows:
        line(f'| {r} | {len(rows)} | {max(b[0] for b in rows):.6f} | {min(b[1] for b in rows):.6f} | {max(b[2] for b in rows):.6f} |')
line()
line('The minimum separation requirement is 450 ms. The last table reports raw extrema for inspection. Peak is scored as the regime or pooled mean of session maxima. The R timing score is the mean absolute error.')
(root/'tables.md').write_text(''.join(out))
old.update(round=1,status='ready_for_b',real_system_mechanisms=[
    '50-channel displacement with switched bank transfer functions and contaminated calibration pulses',
    'causal epoch commits and persistent mechanical load and filling states',
    'orientation, return separation and time-dependent motion and receiver noise',
    'upstream PQRST ODE and continuous ECG across acquisition boundaries'],
    wrong_controls_failed=5,strong_baseline_failed_regimes=4,regimes=4,
    sessions=160,beats=7680,epochs_per_session=4,accuracy_limits=30,oracle_runs=len(oracles),
    development_seed=185612,validation_seed=int((root/'validation.seed').read_text()),
    oracle_headroom_percent=[min(margins),max(margins)],
    max_verifier_seconds=max(times),runtime_headroom=600/max(times),
    controls={name:0.0 for name in controls},r0_replay_reward=1.0,
    evidence='r1/',manifest='r1/freeze.sha256')
(root/'status.json').write_text(json.dumps(old,indent=2)+'\n')
