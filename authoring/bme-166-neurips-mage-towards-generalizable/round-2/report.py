from verify import *
verify()
assert (v/'cleanup.log').read_text().endswith('no remaining task containers or tag\n')
runs=[f'oracle-{s}-{i}' for s in ('dev','fresh') for i in (1,2)]
results={n:get(n)['summary'] for n in runs}
hr=[h for s in results.values() for h in sum(margins(s),[])]
elapsed=max(s['total_elapsed_sec'] for s in results.values())
elapsed_wall=max(wall(n) for n in runs)
rss=max(s['peak_rss_mib'] for s in results.values())
call=max(s['max_call_sec'] for s in results.values())
mempeak=max(int(re.search(r'peak_bytes (\d+)',(v/n/'gate.log').read_text())[1])/2**20 for n in runs)
ctrl={n:get(n+'-dev-1')['summary'] for n in names}
def failed_periods(s):
    return sum(all(x>lim for x,lim in zip(row.values(),contract()[-1])) for rec in s['per_period_ppm'].values() for row in rec.values())
r=[(v/'intro.md').read_text()]
add=r.append
add('## Docker acceptance results\n')
add(f'All four final runs of `solution/solve.sh` passed 46/46 with reward 1.0. Each call passed input preservation, finite float32 output, amplitude and power checks. The two repeated suites each produced identical hashes over all 48 committed traces and identical unrounded scores. Across all 30 comparisons on each suite the minimum and maximum margins are **{min(hr):.2f}% and {max(hr):.2f}%**. Margin is 100 × (1 − measured / ceiling). It applies to the error ceilings. Resource budgets and hard physical invariants are reported separately.\n')
add('| Suite | Verifier s | Whole test.sh s | Longest call s | Peak RSS MiB | Commit SHA-256 |')
add('|---|---:|---:|---:|---:|---|')
for n,s in results.items():
    add(f'| {n} | {s["total_elapsed_sec"]:.3f} | {wall(n):.3f} | {s["max_call_sec"]:.3f} | {s["peak_rss_mib"]:.1f} | `{s["commits_sha256"]}` |')
add(f'\nThe slowest verification used {elapsed:.2f} of 560 seconds (**{560/elapsed:.2f}×**). Including Python startup and the shell script, the slowest test used {elapsed_wall:.2f} of 600 seconds (**{600/elapsed_wall:.2f}×**). Maximum container memory was {mempeak:.1f} MiB.\n')
add('Errors are in millionths. The last row uses the maximum across all period means separately for each metric.\n')
add('| Scope | Metric | Ceiling | Dev | Dev margin | Fresh | Fresh margin |')
add('|---|---|---:|---:|---:|---:|---:|')
dev, fresh=[results['oracle-'+s+'-1'] for s in ('dev','fresh')]
for i,key in enumerate(['36,40,32','40,40,44','32,36,40','40,32,36','Pooled','Worst period']):
    for j,m in enumerate(['Voltage','Bipolar slope','Rhythm','Local peak','Representation']):
        add(f'| {key} | {m} | {contract()[i][j]:g} | {table(dev)[i][j]:.3f} | {margins(dev)[i][j]:.2f}% | {table(fresh)[i][j]:.3f} | {margins(fresh)[i][j]:.2f}% |')
add('\n## Counterexamples and attribution\n')
add('The submitted workspace was absent from the trial artifacts. The source edits recorded by the trial were replayed against the archived starter. The intermediate source printout matched. The restored receiver then passed **58/58, reward 1.0** against the untouched archived tests. All original per-recording, per-period, pooled, worst and ratio values matched the trial exactly. The new verifier ran the identical two files without an adapter. See `a-controls/r1_winner/README.md`, both gate logs, `round-2/harbor-r1.json` and the comparison in `round-2/verify.py`.\n')
add('All five waveform-producing controls completed all 52 calls, passed the 16 non-quality checks and failed all 30 error ceilings. The starter failed on the expected unimplemented method. The table gives pooled errors and the number of periods exceeding all five worst-period limits.\n')
add('| Control | Reward | Voltage | Bipolar slope | Rhythm | Local peak | Representation | Periods | Verifier s |')
add('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
for n,s in ctrl.items():
    fields=[f'{x:.2f}' for x in s['pooled_ppm'].values()] or ['—']*5
    add('| '+' | '.join([n,'0.0',*fields,str(failed_periods(s)) if n!='nop' else '—',f"{s['total_elapsed_sec']:.2f}"])+' |')
add('''
* `r1_winner` uses the original band-limited inverse, learned Jacobians, predictor covariance propagation and exact packet budget.
* `strong_competent_baseline` updates both histories, tests all circular shifts, applies the correct damage budget, solves for skew and loading and enforces energy. It recomputes the active reference after each iteration, keeping it fixed during each local solve. This isolates the effect of accounting for changes of reference inside the joint update.
* `decoupled_or_static` retains the full coupled single-epoch solver and starts both filters afresh for every epoch.
* `two_epoch_history` keeps the two latest innovations in both recurrences with their true decay coefficients. It is identical to the reference through epoch 2.
* `standalone_bypass` fits the Fourier, smoothness and energy constraints using only the observed voltage.
* `nop` leaves the starter untouched.

The first two controls exceeded every recording limit as follows. Each value is the ratio to that regime's own ceiling.

| Control | Widths | Voltage | Bipolar slope | Rhythm | Local peak | Representation |
|---|---|---:|---:|---:|---:|---:|''')
for n in names[:2]:
    for k,row in zip(['36,40,32','40,40,44','32,36,40','40,32,36'],margins(ctrl[n])):
        add('| '+' | '.join([n,k]+[f'{1-x/100:.2f}×' for x in row])+' |')
add('''
## Reproduction

Use the ARM64 CPU base and build the task environment with the tag `bmebench-a-bme-166-neurips-mage-towards-generalizable:r2`. The private `gate` runner accepts the control name or oracle, suite dev, fresh or archived, and a new run ID. Each run uses two CPUs, a 4 GiB memory limit, no network, auto-removal and all four requested thread variables set to 2. The verifier initializes its numerical libraries single-threaded as specified in the contract. The strong, static and two-epoch controls used affinity 0-4,12-14. Other final gates used 7-11,15-19. The task is CPU-only. The manual tag was removed and the cleanup check found no residual task container.

Use `python3 -B round-2/verify.py` for the evidence checks. The private `round-2/` folder contains the lock, seed draw, fresh tests, physical audit, control receipts and timing logs. The public manifest and prohibited-string scan include all binary content. Role A ran the Docker entrypoints directly. Independent Role B verification and a new solver trial remain separate.
''')
(a/'A-REPORT.md').write_text('\n'.join(r))
status=dict(status='ready_for_b',round=2,task_id=a.name,subdomain='T07_NRE',stack='neuro-signal',gpu_required=False,architecture='linux/arm64',
repo_url='https://github.com/kietdoan/mage',commit_sha='7afdd50935b5953bf15ba3af02f1f3988bd86154',
real_system_mechanisms=['Shared active reference with loading-dependent return','Two causal predictor and compression histories','Unflagged fine-link frame rotations and packet damage','Frozen patch telemetry and full encoder readout','Longitudinal bipolar slopes and per-lead energy conservation'],
wrong_controls_failed=len(names),strong_baseline_failed_regimes=4,strong_baseline_failed_periods=failed_periods(ctrl[names[1]]),
control_rewards={n:reward(n+'-dev-1') for n in names},r1_winner_archived_reward=reward('r1_winner-archived-1'),
oracle_rewards={s:[reward(f'oracle-{s}-{i}') for i in (1,2)] for s in ('dev','fresh')},deterministic=True,
receipts='round-2/',headroom_pct=[min(hr),max(hr)],all_comparisons_headroom_pct=[min(hr),max(hr)],min_runtime_factor=min(560/elapsed,600/elapsed_wall),
max_verifier_sec=elapsed,max_test_sh_sec=elapsed_wall,max_call_sec=call,peak_rss_mib=rss,peak_container_mib=mempeak,
checks_per_suite=46,quality_comparisons=30,binding_limits_per_suite=30,periods=12,
fresh_seeds=list(map(int,(v/'seeds.txt').read_text().split())),image_removed=True)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
