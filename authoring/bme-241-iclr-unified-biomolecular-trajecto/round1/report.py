"""Recheck collected Docker results and generate private Role A handoff."""
from pathlib import Path
from hashlib import sha256
import json, re

here = Path(__file__).resolve().parent
task = here.parents[1]/'tasks'/here.name
ev = here/'evidence/r1'
for line in (ev/'freeze.sha256').read_text().splitlines():
    digest, path = line.split()
    assert sha256((task/path).read_bytes()).hexdigest() == digest
controls = ['r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
ablations = ['uncalibrated','matched_filter']
runs = ['dev-1','dev-2','fresh-1','fresh-2']
old = 'r0_winner-previous'
results = {}
wall = {}
for label in [old,*runs,*controls,*ablations]:
    path = ev/label
    d = results[label] = json.loads((path/'results.json').read_text())
    assert d['reward'] == float((path/'reward.txt').read_text())
    m = re.search(r'real\s+(\d+)m([\d.]+)s',(path/'run.log').read_text())
    wall[label] = 60*int(m[1])+float(m[2])
    assert d['counts']['total'] == (143 if label == old else 401)
    if label in runs or label == old:
        assert d['reward'] == 1 and not d['counts']['fail']
    if label in controls:
        assert d['reward'] == 0
    if label in controls[:3]+ablations:
        assert len(d['regime_means']) == 6
        assert all(c['pass'] for c in d['cases'] if c['family']=='integrity_and_contract' or re.search(r'_c\d+$',c['id']))
    if label in controls[3:]:
        assert sum('NotImplementedError' in c['detail'] for c in d['cases']) == 384
    if label != old:
        assert d['ceilings'] == results['dev-1']['ceilings']
        if 'regime_means' in d:
            for name, means in d['regime_means'].items():
                rows = [c['metrics'] for c in d['cases'] if c['family']==name and re.search(r'_c\d+$',c['id'])]
                assert len(rows) == 64
                for k,mean in means.items():
                    assert abs(sum(r[k] for r in rows)/64 - mean)<1e-12
            for k,value in d['pooled'].items():
                assert abs(sum(r[k] for r in d['regime_means'].values())/6-value)<1e-12

original = here.parents[1]/'synth/harbor-jobs/bme-sol-bme-241-iclr-unified-bio-r0-a1-1798642617/bme-241-iclr-unified-biomolecula__AoRfoWJ/verifier/results.json'
trial = json.loads(original.read_text())
for key in ('pooled','regime_means'):
    assert results[old][key] == trial[key]
for prefix in ('fresh','dev'):
    one,two = [results[prefix+'-'+i] for i in ('1','2')]
    assert [c.get('metrics') for c in one['cases']] == [c.get('metrics') for c in two['cases']]
    assert one['regime_means']==two['regime_means']
assert results['dev-1']['pooled'] != results['fresh-1']['pooled']
runtime = 600/max(wall[r] for r in runs)
assert runtime >= 4
def failed(label):
    return sum(not c['pass'] and c['id'].endswith('_regime_sla') for c in results[label]['cases'])
assert failed(controls[1])>=4 and failed(controls[0])>0
contract = (task/'environment/CONTRACT.md').read_text()
limits = results['dev-1']['ceilings']
rows = [r for r in contract.splitlines() if r.startswith('| ') and ' | 0.' in r]
assert len(rows)==5
for i,column in enumerate(('pooled','regime')):
    assert [float(r.split('|')[3+i]) for r in rows]==list(limits[column].values())
assert (ev/'physics.log').read_text().count('scores OK')==6

out = []
add = out.append
add('''# Round 1 Role A engineering report

## Scope

The decoder still has seven inputs, a velocity and a denoiser output, and the original immutable operator prefix. The upstream conditional bridge sampler now generates the intermediate before masking and post-bridge acquisition faults. The verifier uses the pinned prefix in a separate namespace for sampling and cross-checks drift and denoising independently. The upstream Kabsch routine defines alignment. The synthetic four-helix system uses proper rotations, inertial collective modes and collision screening. Each helix has to match the full reference by a proper rigid transform at every endpoint. A mirrored or stretched helix fails even if its neighboring distances are legal.

The equilibrium ensemble lacks the transient screw state. Genuine switches and coherent readout offsets can both shift an entire helix axially across several records. Only the former carries a coupled spin. Overlapping registration faults, missing chains and changing anisotropic gains confound pose and state inference. The verifier tests six physical and acquisition regimes with 64 assemblies each, 55,296 scored transitions per suite, and one independent repeat check. The six stresses are magnification changes, persistent false register, extended occlusion, rapid exchange, biased static sampling and mixed bridge precision.

The oracle fits a curved chart to the resting ensemble. It iterates robust pose consensus, temporal inference over resting and signed active-chain states with a nuisance translation, segmented gain regression and a banded collective trajectory fit. Final proper rigid projection and separation protect geometry. Only call arguments and installed numerical libraries enter the fit. The smoke example is a degenerate static input. It contains no private motion or error draws.

Over-smoothing suppresses fast changes while overcalling switches adds spurious motion to quiet chains. Frame accuracy is sensitive to calibration and pose, whereas inter-chain contacts test local packing. During whole-chain gaps a purely axial excursion can be unobservable. The dedicated gap score measures transverse packing, with full 3D motion and positions still counted by the other scores. These are controlled computational phantoms. No experimental or clinical validation is claimed.

## Evidence

The original trial edits are preserved under a-controls/r0_winner. Its archived Round 0 replay matches all 60 original regime means and all five pooled errors exactly. The same two Python files were installed unchanged on Round 1. The winning method builds a three-mode polynomial ensemble model with thermal corrections, learns second-order dynamics, estimates rigid poses and allows one displaced chain. Its observation model lacks detector gains. Its slip model can explain away true axial motion, and the static ensemble cannot supply the missing screw branch. The calibration and matched-filter controls below test these mechanisms separately.

Numerical controls completed every case with valid fields and geometry. Regime failures below are accuracy failures for those controls.

| Run | Reward | Checks | Failed regimes | Test wall s | Peak RSS MiB |
|---|---:|---:|---:|---:|---:|''')
for label,d in results.items():
    counts=d['counts']
    f = failed(label) if 'pooled' in d and label!=old else '—'
    add(f"| {label} | {d['reward']} | {counts['pass']}/{counts['total']} | {f} | {wall[label]:.3f} | {d['peak_rss_mib']:.2f} |")
add('''
The strong baseline fits the nonlinear ensemble and robust dual-channel poses jointly with temporally regularized modes. It uses a bounded screw matched filter, median smoothing, local gain regression and proper rigid projection. The static control fits the reference to the visible intermediate. The standalone CLI contains the full reconstruction algorithm and runs on a sample, but never installs the required method. Both it and the untouched starter raise NotImplementedError on all cases. Two additional ablations isolate the contributions of detector calibration and switch inference. The latter keeps segmented gains and pose consensus but uses the baseline matched filter.

| Numerical control | Frame | Fast | Quiet | Contacts | Gaps | Failed pooled axes |
|---|---:|---:|---:|---:|---:|---:|''')
for label in controls[:3]+ablations:
    d=results[label]
    vals=' | '.join(f'{v:.7f}' for v in d['pooled'].values())
    add(f"| {label} | {vals} | {d['families']['pooled_contract_slas']['fail']} |")
add('''
The uncalibrated fit meets both pooled motion ceilings but misses frame, contact and gap accuracy. The matched filter with segmented calibration meets the pooled gap target while missing both motion ceilings, frame and contact accuracy. Both fail at least one axis in every regime.

## Oracle margins

Headroom is 100 × (1 − error / limit). Worst is the largest of six regime means separately for each axis. Contacts are fractions, all other errors are in Å. The field and geometry invariants permit zero violations. Percentages do not apply to these discrete checks.

| Reduction | Axis | Ceiling | Dev | Dev margin | Fresh | Fresh margin |
|---|---|---:|---:|---:|---:|---:|''')
margins=[]
for key,lim in limits.items():
    for k,limit in lim.items():
        line=f"| {key if key=='pooled' else 'worst'} | {k} | {limit} |"
        for run in ('dev-1','fresh-1'):
            d=results[run]
            v=d['pooled'][k] if key=='pooled' else max(r[k] for r in d['regime_means'].values())
            pct=100*(1-v/limit)
            margins.append(pct)
            line+=f' {v:.8f} | {pct:.2f}% |'
        add(line)
for run in ('dev-1','fresh-1'):
    add(f'''
### {run} regime margins (%)

| Regime | Frame | Fast | Quiet | Contacts | Gaps |
|---|---:|---:|---:|---:|---:|''')
    for name,r in results[run]['regime_means'].items():
        add(f'| {name} | '+' | '.join(f"{100*(1-v/limits['regime'][k]):.2f}" for k,v in r.items())+' |')
print('\n'.join(out[-24:]))
assert 15<=min(margins)<=max(margins)<=24
cells = [100*(1-v/limits['regime'][k]) for label in ('dev-1','fresh-1')
         for row in results[label]['regime_means'].values() for k,v in row.items()]
assert 15<=min(cells)<=max(cells)<=28
add(f'''
Across both suites the ten binding reductions per suite have {min(margins):.2f}% to {max(margins):.2f}% headroom. Across all 60 regime and axis combinations, including easier regimes, the range is {min(cells):.2f}% to {max(cells):.2f}%.
''')
seed = (ev/'fresh.seed').read_text().strip()
add(f'''
## Reproduction and limits

The task hash manifest in evidence/r1/freeze.sha256 predates the validation seed draw. The fresh run changes only the private entropy base from 138450373265 to {seed} in a temporary copy. All 384 cases are regenerated. Both oracle repeats agree exactly on every recorded case metric within each suite. The verifier also checks both returned fields after 383 intervening calls. The slowest complete test.sh wall time gives {runtime:.2f}× margin against 600 s. Runtime includes startup and scoring. All runs used the required ARM64 tag, two CPUs, four library thread limits of two, no network and a 3 GiB cgroup.

The winning code was independently rebuilt from the saved editing script and matched both installed Python files byte for byte. See evidence/r1/replay.sha256. Run ./validate from this directory to reproduce the Docker checks. Each final run in evidence/r1 has results.json, reward.txt and run.log. The pilot and scale runs are development diagnostics using provisional thresholds or code. The original 48-case-per-regime validation draw showed surplus slack in individual regime cells and was reclassified as calibration data. The final protocol uses 64 cases per regime, tighter individual ceilings and an independent new seed. The earlier runs are retained under evidence/calibration. One early pose-fit pilot exposed a centroid reduction bug that was fixed before the freeze. The private physics check independently recomputed all five scores for one case in each regime, verified perfect truth scores and rejected reflected assemblies. The shared verifier process is for cooperative evaluation and does not provide adversarial sandboxing. The anonymity and pinned-source checks are in audit.py. No new frontier-model trial was run. Prior B and C reports cover Round 0 only.
''')
(here/'A-REPORT.md').write_text('\n'.join(out))
status=json.loads((here/'round0/A-STATUS.json').read_text())
status.update(status='ready_for_b',round=1,wrong_controls_failed=sum(results[r]['reward']==0 for r in controls+ablations),
              strong_baseline_failed_regimes=failed(controls[1]),r0_winner_failed_regimes=failed(controls[0]),
              oracle_rewards={r:results[r]['reward'] for r in runs},
              control_rewards={r:results[r]['reward'] for r in controls+ablations},
              min_headroom_pct=round(min(margins),2),max_headroom_pct=round(max(margins),2),
              max_regime_cell_headroom_pct=round(max(cells),2),runtime_headroom=round(runtime,2),regimes=6,cases_per_regime=64,evidence='evidence/r1')
status['real_system_mechanisms'] += ['Metastable screw motion versus coherent registration error',
                                     'Anisotropic gain changes and exact proper rigid geometry']
(here/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
