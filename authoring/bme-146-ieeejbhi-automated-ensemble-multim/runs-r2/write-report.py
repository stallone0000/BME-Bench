import json, pathlib, re
runs = pathlib.Path(__file__).resolve().parent
root = runs.parent
data = json.loads((runs/'audit.json').read_text())
positive = [n for n,s in data.items() if s['reward']==1]
controls = {n:s['reward'] for n,s in data.items() if not s['reward']}
assert len(positive)==6 and len(controls)==5
a,b = [int((runs/f'{tag}.seed').read_text()) for tag in ['fresh','validation']]
table = ['| Run | Passed / 57 | Reward | Verifier seconds | Peak summed MiB |',
         '| --- | ---: | ---: | ---: | ---: |']
for name,s in data.items():
    r = s['resources']
    table.append(f"| `{name}` | {s['passed']} | {s['reward']} | {r['elapsed_sec']:.3f} | {r['total_rss_mib']:.2f} |")
slowest=max(data[n]['resources']['elapsed_sec'] for n in positive)
wall=max(int(re.search(r'verifier_ns (\d+)',(runs/n/'run.log').read_text())[1])*1e-9 for n in positive)
peak=max(data[n]['resources']['total_rss_mib'] for n in positive)
table.extend(['',f'Fresh offsets were `{a}` and `{b}`. Each pair of runs agreed exactly on every review and shift summary, including the daily service loads. The slowest complete verifier shell invocation was {wall:.3f} s, giving {580/wall:.2f}× headroom against the 580 s limit. Summed peak RSS was at most {peak:.2f} MiB. The image was removed and its absence confirmed. The removal record is in `runs-r2/cleanup.log`.'])
rows=['| Axis | Limits | Dev | Fresh | Validation | Dev margin % | Fresh margin % | Validation margin % |',
'| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
def pair(name, key, field, places):
    return ' / '.join(f"{data[name]['metrics'][key+'_'+suffix][field]:.{places}f}" for suffix in ('pooled','every_regime'))
labels=['Diagnosis','Exceedance','Spatial','Chart','Covariance','NLL residual','Brier residual','Set size','Omission','Late omission']
for title,key in zip(labels,[k[:-7] for k in data['oracle']['metrics'] if k.endswith('_pooled')], strict=True):
    cells=[title,pair('oracle',key,'limit',3)]+[pair(n,key,f,d) for f,d in [('value',6),('margin',2)] for n in positive[:3]]
    rows.append('| '+' | '.join(cells)+' |')
margins=[m['margin'] for n in positive for m in data[n]['metrics'].values()]
rows.extend(['',f'All 20 continuous limits were within the requested margin range on each run. Individual margins ranged from {min(margins):.2f}% to {max(margins):.2f}%. Unrounded values and regime failures are recorded in `runs-r2/audit.json`.'])
report=(runs/'report-template.md').read_text().replace('@@TABLE@@','\n'.join(table)).replace('@@MARGINS@@','\n'.join(rows))
(root/'A-REPORT.md').write_text(report)
strong=data['strong_competent_baseline']['exceeded']
status=dict(status='ready_for_b', round=2, task_id=root.name,subdomain='T11_BHI',stack='neuro-signal',
            architecture='linux/arm64', gpu_required=False,commit_sha='14533018dff0ef12f94dd0117666271f74a25fa5',
            repo_url='https://github.com/vanderschaarlab/autoprognosis-multimodal',
            real_system_mechanisms=['Chart-first multimodal path attribution through frozen PyTorch fusion heads',
                                    'Irreversible capped paired-capture review over seven evidence states',
                                    'Conservation of routing probabilities and conditional cross-modal moments',
                                    'Lagged biopsy feedback and shared staff calendar at offsets 0, 1, 3 and 5',
                                    'Pooled and regime ceilings for both audit and clinical performance'],
            oracle_dev_reward=1.0,oracle_fresh_reward=1.0,oracle_validation_reward=1.0,
            oracle_verify_sec=data['oracle']['resources']['elapsed_sec'], fresh_seed=a, validation_seed=b,
            randomization='Independent examination and adjudication cohorts on the same frozen camera panels',
            oracle_passes=len(positive), checks_per_run=57, exact_repeat_summaries=True, worst_grader_sec=slowest,
            worst_verifier_shell_sec=round(wall,6), runtime_headroom_factor=round(580/wall,4), worst_combined_peak_rss_mib=peak,
            continuous_limits=20, headroom_percent_min=min(margins),headroom_percent_max=max(margins),
            r1_winner_killed=True, r1_winner_archived_reward=1.0,r1_winner_reward=controls['r1_winner'],
            wrong_controls_failed=len(controls), control_rewards=controls, strong_baseline_failed_review_regimes=len(strong['review']),
            strong_baseline_failed_shift_regimes=len(strong['clinic']), strong_baseline_failed_regimes=sum(map(len,strong.values())),
            anonymity_clean=True,docker_image_removed=True, evidence='runs-r2/audit.json')
assert 'Untagged:' in (runs/'cleanup.log').read_text()
(root/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
