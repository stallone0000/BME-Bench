from audit import *

check()
prior=json.loads((r/'prior/A-STATUS.json').read_text())
names=(*runs,*controls,'response_priority')
metrics=read('dev')['summary_metrics']
rows=[]
def line(s=''):
    rows.append(s)
line((r/'intro.md').read_text())
line('## Docker measurements')
line()
line('All runs use the ARM64 task image, two CPU cores, no network, a 4 GiB container and the thread settings in r2/run. The verifier uses one thread per worker. Wall time adds both timed commands, including compilation, smoke, interpreter startup and verification. The resource check counts parent peak RSS plus twice the higher worker peak. Shared pages can be counted multiple times.')
line()
line('| Run | Reward | Checks | Wall s | Peak MiB | Failing regimes |')
line('|---|---:|---:|---:|---:|---:|')
for name in names:
    d=read(name)
    invalid=name in ('nop','standalone_bypass')
    count='API failure' if invalid else str(sum(bool(v) for v in failures(d).values()))
    line(f"| {name} | {d['reward']} | {d['counts']['pass']}/34 | {wall(name):.2f} | {rss(d):.1f} | {count} |")
rooms=[row[-1] for name in runs for row in locks(read(name))]
factor=min(600/wall(n) for n in runs)
line()
line('### Oracle margins')
line()
line('| Measure | Lock | Ceiling | Dev | Margin | Fresh | Margin |')
line('|---|---|---:|---:|---:|---:|---:|')
for (metric,agg,x,cap,h),(_,_,y,_,j) in zip(locks(read('dev')),locks(read('fresh'))):
    line(f'| {metric} | {agg} | {cap} | {x:.7f} | {h:.2f}% | {y:.7f} | {j:.2f}% |')
line()
line(f'The 12 continuous locks have {min(rooms):.2f}% to {max(rooms):.2f}% margin using 100 × (1 − error/ceiling). Minimum time headroom including setup is {factor:.2f}×. Repeated runs match all 12 panel hashes and all unrounded panel and regime metrics on each seed. Each hash covers the committed offsets, W, independently reconstructed states and diagonals. The verifier also compares candidate outputs across workers on a separate probe.')
line()
line('### Controls on the same development acquisitions')
line()
line('| Measure | Winner pooled / worst | Strong pooled / worst | Static pooled / worst | Response-priority pooled / worst |')
line('|---|---:|---:|---:|---:|')
for key in metrics:
    pairs=[]
    for name in (*controls[:3],'response_priority'):
        m=read(name)['summary_metrics'][key]
        pairs.append(f"{m['pooled']:.6f} / {m['worst']:.6f}")
    line('| '+key+' | '+' | '.join(pairs)+' |')
line()
line("The response-priority run lowers pooled response error from 0.010199 to 0.008840 and contrast from 0.013290 to 0.008733. Its sensitivity error climbs from 0.030407 to 0.051880, failing both limits. With the strong calibration heuristic, sensitivity and contrast still pass both limits while drift, response and assay errors fail both. These runs isolate two different causes of failure.")
line()
line('The regime failures below compare individual regime means to the worst-regime ceilings. Pooled failures do not count toward the regime total.')
line()
line('| Regime | Strong baseline violations |')
line('|---|---|')
failed=failures(read('strong_competent_baseline'))
for reg,keys in failed.items():
    line('| '+reg+' | '+(', '.join(keys) or 'none')+' |')
line()
line('### Evidence and limits')
line()
line('The development seed is 3915302640. A separate calibration seed of 243590361 was used for setting limits. The pilot and development logs predate the release freeze and contain provisional ceilings. After freezing task bytes in r2/frozen.sha256, a random validation seed of '+(r/'fresh-seed').read_text().strip()+' was drawn. The fresh test copy differs only by this seed. The draw changes the underlying assays, noise, controls, hidden projections and heads. The design and regime families remain fixed. These are finite-seed tests.')
line()
line('The private r2/results directories contain the actual verifier JSON, reward and shell timing logs. From the benchmark root, run r2/run via its authoring path with candidate name and output label, optionally followed by an absolute test directory. Use oracle for the reference solution. The recovery script takes the original trajectory JSON and a clean destination directory. r2/audit.py checks file hashes, anonymity, the archive, seed isolation, paired repeatability, pooled and worst results, resource margins and the control matrix. The verifier assumes cooperative in-process code. It checks input immutability and samples child counts, with no claim of sandboxing arbitrary hostile submissions.')
(a/'A-REPORT.md').write_text('\n'.join(rows)+'\n')
prior.pop('r0_reproduction_reward',None)
prior.update(round=2,status='ready_for_b',
    real_system_mechanisms=['Irrevocable shared and assay-specific offset estimation under a hidden setting change',
                            'Paired Gaussian paths with independent dense and corrected sparse feedback',
                            'Shared 192-edge commitment across three conditioning lanes and both assays',
                            'Local diagonal, conditional contrast and decoded assay fidelity with six regime locks'],
    rewards={n:read(n)['reward'] for n in names},
    r1_reproduction_reward=read('reproduction')['reward'],
    wrong_controls_failed=sum(read(n)['reward']==0 for n in (*controls,'response_priority')),
    strong_baseline_failed_regimes=sum(bool(v) for v in failed.values()),
    fidelity_headroom_pct=[round(min(rooms),2),round(max(rooms),2)],
    min_runtime_factor_including_setup=round(factor,2),evidence='r2/results',
    validation_seed=int((r/'fresh-seed').read_text()), repeated_seeds_match=True)
(a/'A-STATUS.json').write_text(json.dumps(prior,indent=2)+'\n')
