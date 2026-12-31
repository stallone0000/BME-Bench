from verify import *
old=json.loads((d/'old/A-STATUS.json').read_text())
status={k:old[k] for k in ['task_id','subdomain','stack','gpu_required','repo_url','commit_sha','real_system_mechanisms']}
status['real_system_mechanisms'].extend(['C-arm roll and magnification perturbations of projected conics','counter-directed row banks with separate switching persistence and readout'])
wall=max(results[n]['timings']['total_wall_sec'] for n in names[:2])
status={'status':'ready_for_b','round':2,**status,'studies':192,'regimes':4,
    'validation_seed':int((d/'fresh-seed').read_text()),
    'wrong_controls_failed':5,'strong_baseline_failed_regimes':4,
    'oracle_rewards':{n:1.0 for n in names[:2]},'controls':{n:0.0 for n in names[2:]},
    'min_margin_pct':min(margins),'max_margin_pct':max(margins),
    'worst_wall_sec':wall,'runtime_factor':585/wall,'release_hashes':'r2/frozen.sha256'}
lines=[(d/'intro.md').read_text(),(d/'history.md').read_text()]
def add(s=''):lines.append(s)
add('## Final offline runs')
add()
add('|Run|Reward|Passed / 53|Failed regime families / 4|Failed pooled cells / 6|Seconds|Peak MiB|')
add('|---|---:|---:|---:|---:|---:|---:|')
for name,r in results.items():
    f=r['families']
    count=sum(not x['passed'] for k,x in f.items() if k.startswith('regime_'))
    add(f"|{name}|{float(r['all_passed'])}|{r['counts']['pass']}|{count}|{f['pooled_cross_regime_sla']['fail']}|{r['timings']['total_wall_sec']}|{r['timings']['peak_rss_mib']}|")
add()
add('The no-op fails on the missing implementation. The standalone predictor fails protected-file and call-chain checks. Incomplete families count as failed. All three numerical controls pass every integrity, repeat, blank and budget check on the processed studies.')
add()
add('For runs marked ≥, the verifier stopped after proving that even zero error on every remaining study would violate a common axis across all four regimes. The numbers are lower bounds, never extrapolated estimates. All successful runs covered all studies.')
add()
for n in names[2:5]:
    r=results[n]
    count=r['timings'].get('studies_before_irrevocable_failure',192)
    axes=[m for m in next(iter(caps.values())) if all(r['metrics'][k][m]['value']>caps[k][m] for k in caps)]
    add(f"- {n} processed {count} studies. Shared failed axes include {', '.join(axes)}.")
add()
add('|Pooled error|'+'|'.join(next(iter(caps.values())))+'|')
add('|---|'+'---:|'*6)
for n in names[:5]:
    row=results[n]['metrics']['pooled_cross_regime_sla']
    add('|'+n+(' ≥' if next(iter(row.values()))['lower_bound_only'] else '')+'|'+'|'.join(f"{v['value']:.6f}" for v in row.values())+'|')
add()
add('## Oracle margins')
add()
add('Each percentage is 100 × (1 − error / ceiling), computed before rounding. Runtime factors use the stricter 585 s internal budget. Both seeds also passed the worker repeat check.')
add()
add('|Scope|Metric|Limit|Dev|Dev margin|Validation|Validation margin|')
add('|---|---|---:|---:|---:|---:|---:|')
for label,(k,row) in zip(['Pooled','20','19','18','17'],caps.items()):
    for m,lim in row.items():
        pair=[results[n]['metrics'][k][m]['value'] for n in names[:2]]
        add(f'|{label}|{m}|{lim}|'+'|'.join(f'{x:.7f}|{100*(1-x/lim):.2f}%' for x in pair)+'|')
add()
add(f'Range {min(margins):.2f}% to {max(margins):.2f}%. Worst measured inner time {wall} s, giving {585/wall:.2f}×. The verifier compiles its separate C++ reference before this inner timer. Shell timings including that compilation are in r2/logs/*.log.')
add()
add('## Reproduction')
add()
add('Run from the private r2 folder before any further grader changes. The image is built from the public environment. The launcher uses a fresh container, no network, a 4 GiB limit, two CPUs, the four requested two-thread environment variables and a cleanup trap. Each validation run edits only the seed base inside its temporary container. The public manifest has no private results. The private release manifest also covers the verifier and solution.')
add()
add('''```bash
./build
./check.sh
./run dev oracle
./run validation oracle "$(cat fresh-seed)"
./run r1_winner r1_winner
./suite
python3 audit.py
python3 verify.py
python3 proof.py
docker rmi -f bmebench-a-bme-254-ieeejbhi-togs-gaussian-splatting-w:r2 || true
```''')
(a/'A-REPORT.md').write_text('\n'.join(lines)+'\n')
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
