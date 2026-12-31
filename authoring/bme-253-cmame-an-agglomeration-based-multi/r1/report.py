import json
from pathlib import Path
base=Path(__file__).resolve().parent
a=base.parent
evidence=json.loads((base/'evidence.json').read_text())
runs=evidence['runs']
names=['Core','Spill','Loss','Intact','Late','Charge']
oracle=['dev1','dev2','freshA','freshB']
controls=[n for n in runs if n not in oracle]
report=[(base/'intro.md').read_text().strip(),'','## Development and independent validation','',
'''Calibration used independent development draws. The first holdout (1017965530) passed with 25.32% pooled Loss headroom. It became a calibration sample when the pooled Loss cap changed from 0.00338 to 0.00330. Only the acceptance comparison changed. The task content hashes at both stages are in `r1/cal/freeze.sha256` and `r1/pre-network.sha256`. The later metadata update made offline networking explicit. The solution, generator, physical solver, metrics and all other caps were frozen before drawing 3380121036. Both seeds below were run twice. The two outputs for each seed match byte for byte, including every shot in each regime. Fresh validation covers new arrays and optical realizations within the same eight regime families. It does not guarantee the same margins on arbitrary new regime definitions.''','',
'| Trial | Seed | Reward | Verify s | Budget / time | Peak MiB | Max PCG steps |','|---|---:|---:|---:|---:|---:|---:|']
for n in oracle:
    r=runs[n]
    report.append(f"| {n} | {r['seed']} | {r['reward']} | {r['seconds']:.2f} | {600/r['seconds']:.2f}× | {r['peak']:.1f} | {r['pcg']} |")
report+=['','Headroom is 100 × (1 − measured / limit). Worst is the maximum regime mean on that axis. The verifier uses full precision. The tables show rounded values.','','| Lock | Metric | Cap | Dev | Margin | Fresh | Margin |','|---|---|---:|---:|---:|---:|---:|']
for i,key in enumerate(['pooled','worst']):
    for j,metric in enumerate(names):
        row=f"| {key} | {metric} | {evidence['limits'][i][j]} |"
        for n in ['dev1','freshA']:
            r=runs[n]
            row+=f" {r[key][j]:.8f} | {r['headroom'][i][j]:.2f}% |"
        report.append(row)
report+=['','## Private discrimination checks','',
'''The original run left no workspace snapshot. `a-controls/r0_winner/restore.py` replays the source edits from the session log. `r1/check_archive.sh` installs the same two restored files for the archived grader. The old and new evaluations have matching SHA-256 hashes for both files. The winner completed every physical replay on the new inputs. It failed all six pooled limits and all eight regimes.''','',
'| Control | Reward | Failed regimes | '+' | '.join(names)+' |','|---|---:|---:|'+'---:|'*6]
for n in controls:
    r=runs[n]
    failed=r.get('failed_regimes','Transfer')
    row=f"| `{n}` | {r['reward']} | {failed} |"
    for x in r.get('pooled',[None]*6):
        row+=f' {x:.6f} |' if x is not None else ' — |'
    report.append(row)
report+=['','''Values are pooled losses. The upgraded independent-shot baseline estimates camera displacement, spatial gain, three affine planes and asymmetric contact profiles using robust coupled nonlinear replay within each shot. The shared-geometry control fits all four shots together and allows four private amplitudes per site. It passes pooled Core and Spill while failing Intact in every regime. The static control uses normalized masked smoothing and a first-exposure voltage difference with valid transfer. The standalone control installs the complete working estimator with the starter transfer. The untouched starter also fails bilinear reproduction.

All controls ran inside Docker. The prior winner and both upgraded controls ran with the earlier, looser pooled Loss cap and scored zero. The first development reference run also used this earlier cap and passed both versions. No hidden data or predictions changed. `r1/verify.py` reconstructs the earlier verifier file hash from the final source with just that scalar restored. `r1/confirm.sh` independently rechecks the unrounded regime arrays in the final image with the final verifier constants. See `r1/confirm.log`, `r1/evidence.json` and each named log. The two transfer failures have no numerical scores.

No blind frontier-agent attempt on the new task was made. The evidence establishes rejection of these actual implementations.''']
report.append((base/'archive_summary.md').read_text().strip())
(a/'A-REPORT.md').write_text('\n'.join(report)+'\n')
previous=json.loads((a/'r0/A-STATUS.json').read_text())
previous.update(status='ready_for_b',round=1,wrong_controls_failed=len(controls),strong_baseline_failed_regimes=runs['strong_competent_baseline']['failed_regimes'],
    r0_winner_reward=runs['r0_winner']['reward'],regimes=8,shots_per_regime=192,axes=names,oracle_runs={n:runs[n]['reward'] for n in oracle},
    development_seed=runs['dev1']['seed'],validation_seed=runs['freshA']['seed'],evidence='r1/evidence.json',
    min_runtime_factor=round(min(600/runs[n]['seconds'] for n in oracle),3))
previous['real_system_mechanisms'][-1]='Intermittent contact loss inferred under changing optical sensitivity and displacement'
margins=[x for n in oracle for row in runs[n]['headroom'] for x in row]
previous.update(headroom_pct=[round(min(margins),4),round(max(margins),4)])
(a/'A-STATUS.json').write_text(json.dumps(previous,indent=2)+'\n')
