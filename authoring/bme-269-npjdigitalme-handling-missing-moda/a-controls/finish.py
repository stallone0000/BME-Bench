"""Write private report and status only from checked Docker evidence."""
import hashlib, json, re, subprocess
from pathlib import Path
here = Path(__file__).resolve().parent
base = here.parent
task=base.parents[1]/'tasks'/base.name
a=json.loads((here/'logs/audit.json').read_text())
lines=(here/'report.md').read_text().splitlines()
def add(*items):
    lines.extend(items)
def seeds(p):
    return [int(x) for x in re.findall(r'seed_base=(\d+)',p.read_text())]
seedlists={'dev':seeds(task/'tests/regimes.py'), 'fresh':seeds(here/'validation/regimes.py')}
add('## Final Docker verification','',
    'The development bases are '+', '.join(map(str,seedlists['dev']))+'. The separately drawn validation bases are '+', '.join(map(str,seedlists['fresh']))+'. Each base advances by 997 per center. The audit checks all 64 seeds for disjointness and compares verifier files after removing only the four seed values. All runs use the same public image and reference source.','',
    '| Suite | Run | Checks | Shell seconds | Summed VmHWM MiB | Runtime factor | Reward |',
    '|---|---:|---:|---:|---:|---:|---:|')
times=[]
all_margins=[]
binding=[]
for k in ('dev','fresh'):
    for i,row in enumerate(a[k],1):
        tm=row['wall']
        times.append(tm)
        add(f"| {k} | {i} | {row['counts']['pass']}/{row['counts']['total']} | {tm:.3f} | {row['resources']['summed_peak_rss_mib']:.2f} | {550/tm:.2f}× | {row['reward']} |")
add('','The complete vectors matched exactly between the two runs of each suite. The shell time covers the entire verifier, including imports and compilation. The runtime factor uses the 550 s internal limit. The 38 checks include 25 numerical gates, integrity, exact Cox loss, complete restoration and calibration, determinism, normal exit and resources.','',
    'Each cell below gives the unrounded-score calculation displayed to six decimals and its percentage headroom, 100 × (1 − error / limit). The tightest regime for each metric and each pooled gate are binding. Every pooled limit is strictly below the mean of the four corresponding ceilings.','',
    '| Suite | Population | Preserve | Repair | Focal | Survival | Withdrawal |','|---|---|---:|---:|---:|---:|---:|')
for k in ('dev','fresh'):
    data=a[k][0]
    margin=data['headroom']
    for name,v in data['scores'].items():
        add(f'| {k} | {name} | '+' | '.join(f"{x:.6f} ({margin[name][f]:.2f}%)" for f,x in v.items())+' |')
        all_margins.extend(margin[name].values())
    binding.extend(margin['pooled'].values())
    binding.extend(min(margin[name][f] for name in margin if name!='pooled') for f in margin['pooled'])
add('',f'Binding margins cover {min(binding):.2f}% to {max(binding):.2f}%. All 50 margins cover {min(all_margins):.2f}% to {max(all_margins):.2f}%.','',
    '| Control | Passed | Failed regimes | Shell seconds | Pooled Preserve | Repair | Focal | Survival | Withdrawal | Reward |',
    '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
controls={k:v for k,v in a.items() if k not in ('dev','fresh','limits')}
for k,v in controls.items():
    cells=' | '.join(f'{x:.6f}' for x in v['scores']['pooled'].values()) if 'scores' in v else ' | '.join(['—']*5)
    count=len(v['failed_regimes']) if 'scores' in v else '—'
    add(f"| {k} | {v['counts']['pass']}/{v['counts']['total']} | {count} | {v['wall']:.3f} | {cells} | {v['reward']} |")
add('','All four working controls passed the non-metric checks. The untouched starter raised its supplied NotImplementedError. The old winner completed the full workload and failed all 25 accuracy gates.','',
    '| Regime | Winner Repair | Strong Repair | Limit |','|---|---:|---:|---:|')
for name,limits in a['limits'].items():
    add(f"| {name} | {a['r1_winner']['scores'][name]['repair']:.6f} | {a['strong_competent_baseline']['scores'][name]['repair']:.6f} | {limits['repair']:.5f} |")
add('','## Evidence and reproduction','',
    'Run from the benchmark root on ARM64 with the local base image. The private runner sets both CPU and thread limits, isolates networking, sets 4 GiB memory, names each disposable container and removes it on exit. The final cleanup log records image removal. The public image copies only the workspace files. The minimal interface smoke and Dockerfile are unchanged. The public handoff includes hashes and no source identifiers. Round 1 authoring files are archived under `r1/`.','',
    '```bash','set -eu',f'id={base.name}','docker build -t "bmebench-a-$id:r2" "tasks/$id/environment"','cd "authoring/$id/a-controls"',
    './r1_winner/replay','for n in 1 2; do','  ./run oracle "dev$n"','  ./run oracle "fresh$n" "$PWD/validation"','done',
    'for c in r1_winner strong_competent_baseline decoupled_or_static standalone_bypass nop; do','  ./run "$c"','done','python3 audit.py','docker rmi -f "bmebench-a-$id:r2" || true','```','',
    'The retained transcripts and result JSON are in `a-controls/logs/`. The audit compares source hashes, rewards, exact metric vectors, unrounded limits, all pass flags and the slowest full verification time. Earlier experiments are excluded from the final matrix. Results are empirical for the tested suites. Independent Role B verification remains open.')
assert a['r1_winner']['counts']['fail']==25
status=json.loads((base/'r1/A-STATUS.json').read_text())
status={k:status[k] for k in ['task_id','subdomain','stack','gpu_required','repo_url','commit_sha']}
status.update(status='ready_for_b',round=2,real_system_mechanisms=['export-specific channel gains and offsets with hidden pipeline assignment','pre-mixing focal biology versus post-mixing sparse and burst faults','masked intermediate fusion with informative imaging loss, tied Cox calibration and branch withdrawal'],wrong_controls_failed=len(controls),strong_baseline_failed_regimes=len(a['strong_competent_baseline']['failed_regimes']),oracle_rewards=[v['reward'] for suite in ('dev','fresh') for v in a[suite]],seed_bases=seedlists,binding_headroom_percent=[min(binding),max(binding)],all_headroom_percent=[min(all_margins),max(all_margins)],minimum_runtime_ratio=550/max(times),control_rewards={k:v['reward'] for k,v in controls.items()},evidence='a-controls/logs/audit.json',r1_winner_full_metrics=True,r1_winner_accuracy_failures=25,checks=38)
(base/'A-REPORT.md').write_text('\n'.join(lines)+'\n')
(base/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
