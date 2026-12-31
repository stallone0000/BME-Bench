exec(open('r1/check-results.py').read())
L=[(root/'report.md').read_text()]
def line(x=''):
    L.append(x)
fresh=data['final-fresh']['suite']
line('## Frozen Docker evidence')
line()
line(f'The final image bmebench-a-{Path.cwd().name}:r1 was built from environment only. Each run used automatic removal, no network, two CPUs, a 4 GiB container limit, no additional swap, and OpenBLAS, OMP, MKL and Torch thread settings of two. See run, r1/final-build.log, r1/locked.sha256 and the per-run directories. Each directory contains run.log and, for graded runs, results.json and reward.txt. The default suite is 286101. The fresh suite {fresh} was drawn after freezing the task. The fresh runner imports the same verifier and changes only SUITE before calling main. Both suites were repeated in clean containers. Every pooled and site value matched exactly across repeats within each seed.')
line()
line('| Run | Reward | Checks passed | Seconds | Runtime factor | Charged MiB |')
line('|---|---:|---:|---:|---:|---:|')
for k in oracles+controls+['replay']:
    d=data[k]
    tm=d['timing']['total_sec']
    speed=f'{540/tm:.2f}×' if k in oracles else '—'
    line(f"| {k} | {d['reward']} | {d['counts']['pass']}/{d['counts']['total']} | {tm:.3f} | {speed} | {d['peak_rss_mib']:.2f} |")
line()
line('### Headroom on every loss and memory charge')
line()
line('Headroom is 100 × (1 − value / ceiling). All comparisons use unrounded values. Time is assessed separately against the required fourfold factor.')
line()
line('| Check | Cap | Dev | Margin | Fresh | Margin |')
line('|---|---:|---:|---:|---:|---:|')
a,b=map(lambda k:measured(data[k]),oracles[:2])
for name,c in a.items():
    f=b[name]
    line(f"| {name} | {c['ceiling']:.2f} | {c['value']:.5f} | {margin(c):.2f}% | {f['value']:.5f} | {margin(f):.2f}% |")
line()
line('### Controls')
line()
line('All five controls live in a-controls. The replay uses the archived shell payload. Its two module hashes match the preserved sources. The strong heuristic shares the full two-group registration, initial gain and bad-block correction and encoder with the oracle. It alternates five robust median gain and variance-weighted organ updates. The static control is the previous author oracle with a fixed unit flat field. The supervised standalone CLI fits and predicts on a separate fixture but supplies neither required module. The nop leaves the original stubs untouched. The latter two fail the interface.')
line()
line('| Control | Site | Bulk | Small | Tails | Repeat | Balance | Failed axes |')
line('|---|---|---:|---:|---:|---:|---:|---:|')
for k in ['replay',*controls[1:3]]:
    d=data[k]
    for name,values in {**d['sites'],'pooled':d['pooled']}.items():
        if not values: continue
        count=sum(not c['passed'] and c['name'].startswith(name+'_') for c in d['cases'])
        line('| '+k+' | '+name+' | '+' | '.join(f'{x:.3f}' for x in values.values())+f' | {count} |')
line()
line('The first r0_winner Docker run recorded 0.0. It completed Motion, Response and Clearance, exceeding all 15 quality limits there before reaching 540 s in Compound cohort index 5. It has no pooled score. A separate diagnostic replayed all ten Compound cohorts from the same suite through the exact preserved modules, extraction script and fixed trainer. All five errors exceeded their caps. The replay row above is a complete second r0_winner run against the unchanged verifier. It passed every interface and resource check, failed all 25 quality checks and reproduced both the three original site scores and the supplemental Compound measurements exactly. See r1/replay/results.json and r1/compound/diagnostic.json.')
for k in controls[1:3]:
    if data[k]['abort_reason']:
        line(k+' also failed a hard gate. '+data[k]['abort_reason'])
line()
line('### Independent checks and training ablation')
line()
line('The private physics check verifies nested quadrature against compartment formulas, detector blur, zero padding, block geometry, randomization maps, nominal ranges, and synthetic score identities. See r1/final-physics/run.log. The ablation in r1/ablation/run.log measures the initial supervised head versus the full paired refinement on identical representations and cohorts, outside grading. The columns follow the same five-loss order as above.')
line()
line('| Site | Supervised only | Full weak and strong training |')
line('|---|---|---|')
for x in (root/'ablation/run.log').read_text().splitlines():
    if '[[' not in x: continue
    name,pair=x.split(' ',1)
    m,n=json.loads(pair)
    assert all(abs(a-b)<.00001 for a,b in zip(n,data['final-dev']['sites'][name].values()))
    line('| '+name+' | '+' | '.join(', '.join(f'{z:.3f}' for z in y) for y in [m,n])+' |')
line()
line('### Reproduction')
line()
line('Build the exact tag from the task environment. From this authoring directory run ./run oracle final-dev and ./run oracle final-fresh $(cat r1/fresh-seed), then use the same commands with repeat-dev and repeat-fresh as run labels. Run ./run followed by each control name, ./run physics final-physics, ./run compound, ./run ablation and ./run r0_winner replay. Run python3 r1/check-results.py and python3 audit_handoff.py. Delete the task image tag after verification. The checks establish performance for these suites on this ARM64 environment. Other hosts, random draws and independent implementations can differ.')
Path('A-REPORT.md').write_text('\n'.join(L)+'\n')
status=json.loads(Path('r1/original/A-STATUS.json').read_text())
ms=[margin(c) for k in oracles for c in measured(data[k]).values()]
status.update(status='ready_for_b',round=1,wrong_controls_failed=5,strong_baseline_failed_regimes=4,
  oracle_rewards={k:data[k]['reward'] for k in oracles},control_rewards={k:data[k]['reward'] for k in controls},
  r0_winner_completed_sites=4,r0_winner_first_run_timeout=True,r0_winner_full_replay_reward=retry['reward'],r0_winner_supplemental_site='compound',
  headroom_pct=[min(ms),max(ms)],runtime_factor_min=min(540/data[k]['timing']['total_sec'] for k in oracles),
  dev_seed=286101,fresh_seed=fresh,report='A-REPORT.md',receipt_dir='r1')
status['real_system_mechanisms'].append('scan-specific gain drift and transient detector module losses')
Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
