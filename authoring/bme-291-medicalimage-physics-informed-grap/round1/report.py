"""Build the Role A evidence record from frozen scores and check release gates."""
from margins import *
import subprocess
import hashlib
import statistics

task=Path('../../tasks')/Path.cwd().name
subprocess.run(['sha256sum','-c',(root/'frozen.sha256').resolve()],cwd=task,check=True)
subprocess.run(['sha256sum','-c',root/'winner.sha256'],check=True)
seed=int((root/'fresh-seed').read_text())
runs=['dev1','dev2','fresh1','fresh2']
controls=['r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
def elapsed(name):
    return int((root/name/'ns').read_text())/1e9
def count_bad(r):
    return sum(not x['quant_ok'] for x in r['cases'])
def misses(r):
    return [x['name'] for x in r['checks'] if not x['pass'] and (x['family'].startswith('regime_') or x['family']=='pooled')]
def result(name,check):
    return next(c for c in load(name)['checks'] if c['name']==check)
for name in runs+controls:
    r=load(name)
    assert r['reward']==float((root/name/'reward.txt').read_text())==int(name in runs)
    if name!='nop':
        assert len(r['cases'])==6 and all(len(g['per_case'])==144 for g in r['cases'])
        assert r['counts']['total']==58
        for g in r['cases']:
            assert all(abs(statistics.mean(column)-val)<1.e-12 for column,val in zip(zip(*g['per_case']),r['regime_means'][g['regime']]))
    if name in runs:
        assert elapsed(name)<145 and all(15<=x<=24 for x in margins(r).values())
    if name.startswith('fresh'):
        src=(task/'tests/run_verifier.py').read_text()
        assert (root/name/'run_verifier.py').read_text()==src.replace('SEED = 7096214',f'SEED = {seed}')
for prefix in ('dev','fresh'):
    assert load(prefix+'1')['cases']==load(prefix+'2')['cases']
assert count_bad(load(controls[1]))>=4
assert load('fresh1')['cases']==load('pre-erratum/fresh1')['cases']
assert load('dev1')['cases']==load('pre-erratum/dev1')['cases']
assert load('r0_winner')['cases']==load('pre-erratum/r0_winner')['cases']
assert len(misses(load('r0_winner')))>0
assert load('original')['regime_means']==json.loads((root/'replay.json').read_text())['archived_means']
assert load('original')['reward']==1.
assert load('standalone_bypass')['regime_means']==load('dev1')['regime_means']
assert result('r0_winner','all_cases_interface_ok')['pass']
assert result('strong_competent_baseline','physical_invariants_all_cases')['pass']
text=[]
emit=text.append
emit(f"""# Round 1 engineering report

## Scope and physical interpretation

The task remains a single subject-specific peak-systolic inverse problem in the carotid graph code. See PROVENANCE.md for the source mapping, exact revision and study scope. The public main.py and transforms/fem.py have identical bytes to Round 0. Their graph path computes the directed neighborhood Jacobian, contracted second differences, continuity, convective and viscous momentum terms and projected wall traction. The verifier independently recomputes all diagnostics. parity.sh extracted the original six functions from the local checkout and evaluated identical edges in PyTorch on one additional phantom per regime. The measured result was { (root/'parity.log').read_text().strip() }.

The controlled extension models phase and magnitude of a mixed stationary and moving voxel. A latent moving fraction changes with position and slab, and each channel of each slab can sample a different beat amplitude. Both encodings wrap. The bulk-flow target belongs to a reference beat. Correcting the background alone cannot restore the missing velocity scale. The instantaneous velocity must obey no slip and all 25 section fluxes even where both acquisitions drop out. The model uses manufactured kinematics and a simplified coherent signal, with no patient material, real sequence reconstruction, pressure solution or clinical cutoffs.

The private generator uses curved, tapered disks, rotation, node permutations and directed 13-neighbor graphs. It transports a blunt base profile and smooth displacement and stream potentials through the tube. Localized axial perturbations add focal redistribution and swirl. The grader checks the clean field against the same safety limits before scoring. Groups emphasize beat disagreement, wall mixing, bulb and jet aliasing, vortex with contiguous loss, drift with phase corruption, and combined low signal. Each includes 144 different vessels. Regime labels, latent parameters, sampling weights and seeds stay private.

## Inference and scoring

The public document defines the forward signal, observables, frame conventions, invariants and scoring. Only an 80-point interface smoke is bundled. The private implementation fits a robust quadratic background and estimates fraction offsets from complex circle residuals. It couples wrap assignments, vector reliability, slab scaling and the field using iterative weighted fits. The small block of beat amplitudes is eliminated in the linearized normal equations. A no-slip potential basis transports section flux, with disk integrals centered using the supplied quadrature. Factoring the design into section and longitudinal matrices reduces the cost of repeated fits. The solver uses only input arrays and installed CPU libraries.

Field accuracy competes with outlier rejection. Secondary motion and wall traction reward resolved transverse and near-wall structure. Smoothing can improve the double-dropout error while erasing localized shear. Continuity and momentum compare the reconstructed derivatives to clean graph derivatives, so zeroing the residuals is insufficient. All six per-case errors must meet both their regime mean ceilings and their pooled mean ceilings. Speed, wall and mass constraints apply to every vessel individually.

## Winner recovery

The replay in a-controls/r0_winner includes the workspace-writing portions of trajectory items 7, 13, 16, 19 and 22. Scratch replay on the archived starter produced identical files to those installed on both tasks. The rebuilt archived environment and archived verifier reproduced 81/81 checks, reward 1.0 and exact equality of all 65 original regime and pooled values. See runs-r1/replay.json, winner.sha256 and original/results.json. The unchanged code completed all 864 new vessels. Its use of the higher encoding as an unwrapped anchor and of gain as linear attenuation is inconsistent with the new acquisition.

## Docker runs

All evidence below comes from direct Docker runs on ARM64 using the physics-robotics base with tag bmebench-a-{Path.cwd().name}:r1. run.sh launches disposable isolated containers with two CPUs, no network, 3 GiB memory plus swap combined and all four launch thread counts set to two. The verifier runs one unprivileged, single-threaded numerical worker with the GPU hidden. Durations cover test.sh from integrity checking through reward output. Runtime margin uses the stricter 580 s budget. Memory is the cgroup peak including installation. Files live under runs-r1/<run>. No native Harbor solver trial was run for Round 1.

| Run | Checks passed | Reward | Seconds | Peak MiB | Runtime margin |
|---|---:|---:|---:|---:|---:|""")
for name in runs+controls:
    r=load(name)
    counts=r['counts']
    t=elapsed(name)
    peak=int((root/name/'peak').read_text())/2**20
    emit(f"| {name} | {counts['pass']}/{counts['total']} | {r['reward']} | {t:.3f} | {peak:.1f} | {580/t:.2f}× |")

emit("""
## Discrimination

The strong baseline uses the same drift removal, complex signal demixing, potential space, flux constraints, wrapped robust regression and noise model as the reference implementation. It performs a 51-point circular profile search per slab and encoding for beat amplitudes before fitting the field. Fixing those estimates loses the feedback between velocity shape and calibration. The static control transports a flux-normalized parabolic profile with the supplied section slopes. The standalone implementation performs the full numerical reconstruction by replacing the public entry point, omitting the required reconstruction hook. Its accuracy is identical to the oracle and the two pipeline checks reject it. The untouched starter raises NotImplementedError on the first case.

| Control | Regimes failed | Quantitative misses | Field | Secondary | Wall | Continuity | Momentum | Blind |
|---|---:|---:|---:|---:|---:|---:|---:|---:|""")
for name in controls[:-1]:
    r=load(name)
    emit(f"| {name} | {count_bad(r)}/6 | {len(misses(r))}/42 | "+' | '.join(f'{v:.6f}' for v in r['regime_means']['Pooled'])+' |')
emit('')
for name in controls[:3]:
    emit(f"- {name} physical checks recorded {result(name,'physical_invariants_all_cases')['detail']}.")
emit("""
### Regime detail for the strong control

| Group | Field | Secondary | Wall | Continuity | Momentum | Blind |
|---|---:|---:|---:|---:|---:|---:|""")
for group,vals in load(controls[1])['regime_means'].items():
    emit('| '+group+' | '+' | '.join(f'{x:.7f}' for x in vals)+' |')

emit(f"""
## Freeze and validation

An initial 96-vessel-per-regime freeze scored 1.0 on both development and seed 256038204. Four holdout margins were outside the target band, ranging from 14.87% to 27.69%. The initial tree and results are retained under runs-r1/initial. That seed became part of calibration. We increased each group to 144 independent vessels, preserving the first 96, and recalibrated on development and stress measurements. Neither the solver nor the signal model changed. The pre-freeze runs are calibration data only. In particular the pilot used provisional ceilings.

limits.py uses sample-count weighting of the 144-case development and stress groups, the 96-case groups starting at 2267185 and the 64-case groups starting at 882931. It targets 19.5% headroom with a half-point buffer inside the requested band for the two 144-case calibration suites. freeze.sh builds the environment, checks it, saves the file digests, then draws an independent validation seed. Development starts at 7096214. The final validation seed is {seed}. Within each suite the case seed is the base plus 100 times the zero-based regime index plus the case index and an additional 1000 for indices 96 through 143. run.sh overrides only the seed line on validation. An independent data audit found that the stated maximum low-range half-period needed to cover 0.4644 m/s. The final public upper bound is 0.47 m/s. After the seed draw only that documentation bound and the corresponding file hash changed. The pre-erratum hashes and first holdout are preserved in runs-r1/pre-erratum. The solver, phantom generator, seed and ceilings stayed fixed. Both populations passed check_data.sh, covering schema, missingness, velocity ranges, graph structure, frame, areas, clean flux and no slip. See runs-r1/data.log. The full arrays of per-case measurements match exactly between the two executions of each suite. The same public limits apply to both.

The tables give group means and percentage headroom, computed as 100 × (1 − mean / ceiling). This band applies to all 42 statistical error ceilings. Per-vessel hard constraints, diagnostic equality and resource budgets are separate checks.""")
for name in ['dev1','fresh1']:
    r=load(name)
    h=margins(r)
    emit(f"""
### {name}

Headroom spans {min(h.values()):.3f}% to {max(h.values()):.3f}%. Physical results were {result(name,'physical_invariants_all_cases')['detail']}.

| Group | Field | Secondary | Wall | Continuity | Momentum | Blind |
|---|---:|---:|---:|---:|---:|---:|""")
    for k in limits:
        emit('| '+k+' | '+' | '.join(f'{x:.7f} ({h[k,m]:.2f}%)' for m,x in zip(metrics,r['regime_means'][k]))+' |')
emit("""
## Release evidence

audit.py parses the public and private task files, checks the identifier denylist, compares all 42 published thresholds with the hidden grader and generates PUBLIC-HANDOFF.md. runs-r1/frozen.sha256 identifies the scored code. The public file hashes include the Dockerfile. The task tree contains no control runs or provenance. Author attribution and the source notice stay with the private upstream records. The reported recovery and discrimination apply to the archived implementation and the listed controls. A new blind agent trial is still a separate test.
""")
Path('A-REPORT.md').write_text('\n'.join(text))
status=json.loads(Path('round0/A-STATUS.json').read_text())
hs=[v for name in runs for v in margins(load(name)).values()]
status.update(round=1,status='ready_for_b',
    real_system_mechanisms=['complex two-compartment dual-VENC measurements with unknown slab and beat effects',
    'no-slip geometry-conditioned velocity transport with conserved section flux',
    'directed graph continuity, momentum and tangential wall traction with double-dropout evaluation'],
    wrong_controls_failed=len(controls),strong_baseline_failed_regimes=count_bad(load(controls[1])),
    controls={c:load(c)['reward'] for c in controls},
    oracle_rewards={n:load(n)['reward'] for n in runs},cases_per_regime=144,regimes=6,continuous_ceilings=42,
    dev_seed=7096214,fresh_seed=seed,headroom_pct=[min(hs),max(hs)],
    worst_runtime_margin=580/max(map(elapsed,runs)),archived_replay_reward=1.0)
Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
