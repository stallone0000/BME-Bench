"""Generate private result tables from checked receipts."""
import json
from pathlib import Path
from limits import POOL,MAXIMUM
locked=Path('logs/locked')
stats=json.loads((locked/'summary.json').read_text())
seed=int((locked/'seed').read_text())
dev=stats['oracle-17031-1']
fresh=stats[f'oracle-{seed}-1']
def cols(row):
    return ' | '.join(f'{x:.8f}' for x in row)
def both(row):
    return row['pooled']+row['worst']
runs=[row for k,row in stats.items() if k.startswith('oracle-')]
low=min(min(a['headroom']) for a in runs)
high=max(max(a['headroom']) for a in runs)
worst=max(a['wall'] for a in runs)
report=Path('report_intro.md').read_text().strip()+f"""

After freezing the revised task and private harness we drew validation seed {seed} using system randomness. The two runs for each seed used separate containers. Each pair produced the same SHA-256 over all returned centroid and float64 radius bytes. Every identity, completeness, geometry and conservation check passed. The maximum predicted relative mass deviation over these runs was {max(r['mass_error'] for r in runs):.3g} against the hard 0.001 tolerance. No percentage margin is assigned to exact physical, interface or identity requirements.

## Accuracy and resources

Headroom is 100 × (1 − measurement / limit). The binding value for a shared regime ceiling is the largest unrounded regime mean on that axis. The five pooled and five worst-regime gates are independent. Their margins span {low:.2f}% to {high:.2f}% across the two suites.

| Gate | Limit | Development | Margin | Fresh | Margin |
|---|---:|---:|---:|---:|---:|
"""
names=['LV loss','Wall loss','Emptying rate (1/s)','Sector thickness (mm)','Through-plane slope']
for j,limit in enumerate(POOL+MAXIMUM):
    title=('Pooled ' if j<5 else 'Maximum ')+names[j%5]
    report+=f"| {title} | {limit} | {both(dev)[j]:.8f} | {dev['headroom'][j]:.2f}% | {both(fresh)[j]:.8f} | {fresh['headroom'][j]:.2f}% |\n"
report+=f"""
| Run | Wall s | Grading s | Peak RSS MiB | Output SHA-256 |
|---|---:|---:|---:|---|
"""
for k,row in stats.items():
    if k.startswith('oracle-'):
        report+=f"| {k} | {row['wall']:.3f} | {row['elapsed']:.3f} | {row['rss']:.2f} | `{row['sha256']}` |\n"
report+=f"""
The slowest wall time of {worst:.3f} s leaves {600/worst:.2f}× under 600 s. Wall times include Docker startup, solution installation, smoke, input generation, reconstruction, scoring and cleanup. The grading column starts inside the Python evaluator. The CPU-only image uses the imaging-gpu base on Linux ARM64 with two CPUs, 3 GiB container memory, no network and no GPU. Cgroup peaks are in the receipts.

## Adversarial controls

The winning implementation was recovered from the archived agent trajectory and its original starter. The recovery script and source hashes are in `a-controls/r0_winner/`. On the archived suite the recovered bytes earned 1.0 with 27/27 checks and an exact match to all 12 original regime results and the pooled metrics. On this round precisely the same component file completed every study. All 216 studies violated mass conservation and the largest drift was {stats['r0_winner']['mass_error']*100:.3f}%. Its continuous scores also independently fail the task.

The strong control retains the winner's second-order tracking and paired subpixel likelihood fit. It removes calibrated cross-talk, fits three separate closed cycles, estimates local uncertainty from wall contrast, pools through-plane curvature after removing translation and static taper and enforces navigator-based conservation. The decoupled control also corrects cross-talk and volume, using the preceding reference's full independent contour solver per layer without joint surface inference. Both controls completed the suite with correct identity and valid geometry and mass. The standalone submission successfully returned finite contours through its own callable but left the required class methods unimplemented. The no-op used the untouched starter.

| Submission | Reward | LV | Wall | Rate | Thickness | Slope | Failed regimes |
|---|---:|---:|---:|---:|---:|---:|---:|
"""
for k,row in stats.items():
    if k.startswith('oracle-'): continue
    vals=cols(row['pooled']) if 'pooled' in row else '— | — | — | — | —'
    count=sum(n>0 for n in row['violations'].values()) if 'violations' in row else 'Entry point'
    report+=f"| `{k}` | {row['reward']} | {vals} | {count} |\n"
strong=stats['strong_competent_baseline']
multi=sum(n>=2 for n in strong['violations'].values())
failed=sum(n>=1 for n in strong['violations'].values())
report+=f"""
The upgraded baseline exceeded at least one regime ceiling in {failed}/6 regimes and at least two in {multi}/6. Full-precision values are in `a-controls/logs/locked/summary.json`.

| Strong control regime | LV | Wall | Rate | Thickness | Slope | Missed ceilings |
|---|---:|---:|---:|---:|---:|---:|
"""
for k,row in strong['regimes'].items():
    report+=f"| {k} | {cols(row)} | {strong['violations'][k]} |\n"
report+=f"""
## Reproduction and handoff

Build the environment directory with `docker build -t bmebench-a-{Path.cwd().parent.name}:r1 .`. In the private `a-controls` directory run `./run oracle 17031 36` twice and `./run oracle {seed} 36` twice. Use the five control names in the table in place of oracle with development seed 17031. Use `./run audit`, `./extremes` and `./replay` for supplemental checks. The common wrapper sets all four thread variables to two, caps each container at two CPUs, enables automatic removal and installs exit cleanup. Run `python3 -B verify_receipts.py` against the saved logs and `python3 handoff_check.py` for public integrity. The temporary image was removed after verification.

Role A's validation is private. The old single-plane tests and earlier authoring artifacts are preserved under `round0/`. Role B owns the new blind verifier and Harbor baselines. There has been no new live solver trial. The public manifest covers ten files and the scan also covers the two private solution files in the task tree.
"""
Path('../A-REPORT.md').write_text(report)
a=json.loads(Path('../round0/A-STATUS.json').read_text())
a.update(round=1,wrong_controls_failed=5,strong_baseline_failed_regimes=failed,
         strong_baseline_multiple_axis_failures=multi,r0_winner_reward=0.0,
         oracle_rewards=[r['reward'] for r in runs],dev_seed=17031,
         validation_seed=seed,deterministic_replays=True,
         headroom_percent=[round(low,3),round(high,3)],runtime_headroom=round(600/worst,3),
         real_system_mechanisms=[
             "Cardiac MR connected-component Beta scoring and synchronized layer assignment",
             "Calibrated slice cross-talk and phase-resolved navigator depth",
             "Coupled subpixel endocardial and epicardial reconstruction through dropout",
             "Hard myocardial volume conservation under longitudinal shortening",
             "Cavity emptying rate, sector thickness and through-plane slope"])
Path('../A-STATUS.json').write_text(json.dumps(a,indent=2)+'\n')
