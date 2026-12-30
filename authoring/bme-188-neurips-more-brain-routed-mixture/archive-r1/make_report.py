"""Build the Role A receipt from the recorded Docker verifier responses."""
from pathlib import Path
import ast
import json
import re
import hashlib

a = Path(__file__).resolve().parent
base = a.parents[1]
t = base/'tasks'/a.name
out = a/'results/r1/final'
spec = json.loads((a/'seed_spec.json').read_text())
def read(name):
    return json.loads((out/(name+'.json')).read_text())
def reward(name):
    return float(re.search(r'^reward ([0-9.]+)$',(out/(name+'.log')).read_text(), re.M)[1])
def time(name):
    m = re.search(r'^real\s+(\d+)m([\d.]+)s',(out/(name+'.log')).read_text(), re.M)
    return int(m[1])*60+float(m[2])
limits = {x.targets[0].id:ast.literal_eval(x.value)
          for x in ast.parse((t/'tests/run_verifier.py').read_text()).body
          if isinstance(x,ast.Assign) and x.targets[0].id.startswith('LIMITS_')}
pool, worst = limits['LIMITS_POOLED'],limits['LIMITS_REGIME']
names = ['r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop','static_leak']
def failed_regimes(name):
    return {k[:3]:[m for m,lim in worst.items() if r['mean'][m] > lim]
            for k,r in read(name)['regimes'].items()
            if r['mean'] and any(r['mean'][m] > lim for m,lim in worst.items())}
record = next((base/'synth/harbor-jobs/bme-sol-bme-188-neurips-more-bra-r0-a1-1798612418').glob('bme-*/verifier/results.json'))
assert read('replay')['regimes'] == json.loads(record.read_text())['regimes']
assert reward('replay') == 1 and read('replay')['counts']['pass'] == 40
oracle_runs = ('dev','fresh','holdout','stress','dev_repeat','fresh_repeat')
for label in ('dev','fresh'):
    assert read(label)['regimes'] == read(label+'_repeat')['regimes']
for name in oracle_runs:
    r = read(name)
    assert reward(name) == 1 and r['counts']['pass'] == 54
    assert r['summary']['exact_O_count'] == 36 and time(name) <= 150
    for key, lim in [('pooled',pool),('max_regime',worst)]:
        for m in pool:
            e = r['summary'][key][m]
            assert .15 <= 1-e/lim[m] <= .24, (name,key,m,e,lim[m],1-e/lim[m])
for name in ('r0_winner','decoupled_or_static','nop'):
    old = json.loads((out.parent/'prelock'/(name+'.json')).read_text())
    assert old['regimes'] == read(name)['regimes'], name
for name in names:
    assert reward(name) == 0 and read(name)['counts']['total'] == 54
for name in ('r0_winner','strong_competent_baseline'):
    assert read(name)['summary']['total_subjects'] == 36
    assert read(name)['families']['F1_integrity_and_ast']['fail'] == 0
    assert read(name)['families']['F2_interface_and_contract_guards']['fail'] == 0
    assert len(failed_regimes(name)) >= 4
    assert time(name) < 600
for f in ['base_encoders.py','brain_moe_encoder.py','routers.py','prf.py']:
    assert (t/'environment'/f).read_bytes() == (base/'easy-pool'/(a.name+'__round-0')/'environment'/f).read_bytes()
contract = (t/'environment'/'CONTRACT.md').read_text()
for k,label in zip(pool,['W','X','Spatial differences of X','Adaptation S','Clean test BOLD','C'],strict=True):
    assert f"| {label} | {pool[k]} | {worst[k]} |" in contract
assert read('standalone_bypass')['regimes'] == read('dev')['regimes']

def table(name):
    d=read(name)
    return f"| {name} | {reward(name):.1f} | {d['counts']['pass']}/{d['counts']['total']} | {d['summary']['exact_O_count']} | {time(name):.2f} | {d['summary']['peak_rss_mib']:.1f} |"
def fmetrics(name):
    r=read(name)['summary']
    return '| '+name+' | '+' | '.join(f"{r['pooled'][m]:.5f}" for m in pool)+' |'
def metric_rows():
    for title, key, lim in [('Pooled','pooled',pool),('Worst','max_regime',worst)]:
        for m,l in lim.items():
            v,h,u,w=[read(name)['summary'][key][m] for name in ('dev','holdout','stress','fresh')]
            yield f'| {title} | {m} | {l} | {v:.7f} | {1-v/l:.2%} | {h:.7f} | {1-h/l:.2%} | {u:.7f} | {1-u/l:.2%} | {w:.7f} | {1-w/l:.2%} |'
def regimes():
    for name in ('r0_winner','strong_competent_baseline','decoupled_or_static','static_leak'):
        fail=failed_regimes(name)
        yield f"* {name} exceeds continuous regime limits in {len(fail)}/12 regimes. " + ', '.join(f"{k} ({'/'.join(v)})" for k,v in fail.items())+'.'
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

runs = ['replay','dev','holdout','stress','fresh','dev_repeat','fresh_repeat']+names
def margins(run):
    return [v[k] for v in read(run)['summary']['headrooms'].values() for k in ('pooled_pct','max_regime_pct')]
room = margins('dev')+margins('fresh')+margins('holdout')+margins('stress')
factor=600/max(map(time, oracle_runs))
status=dict(status='ready_for_b',round=1,task_id=a.name,subdomain=spec['subdomain'],
            stack=spec['stack'],gpu_required=False,repo_url=spec['repo_url'],commit_sha=spec['head_sha'],
            real_system_mechanisms=['voxel pRF calibration','divisive adaptation history','paired-plane leakage with latent navigator states','gaze registration and censored multi-run deconvolution','hierarchical expert and attention conditioning'],
            wrong_controls_failed=len(names), strong_baseline_failed_regimes=len(failed_regimes('strong_competent_baseline')),
            base_seeds=dict(development=7392051,recalibration=[95082032,57143927],fresh=17041082),
            reproducible_full_suite_scores=True,
            verifier_checks=54,regimes=12,subjects=36,rewards={k:reward(k) for k in runs},
            worst_runtime_factor=round(factor,3),continuous_headroom_pct=[round(min(room),3),round(max(room),3)],
            contract_sha256=digest(t/'environment/CONTRACT.md'),evidence='results/r1/final/')
text = f"""# Role A engineering report · Round 1

## Decision

The reference passed all 54 checks on four 36-subject suites. These comprised development, two recalibration suites and one previously unseen validation cohort. A second Docker run for each of development and fresh validation reproduced the complete subject scores exactly. All {len(names)} negative controls failed. Continuous headroom spans {min(room):.2f}% to {max(room):.2f}%. The slowest oracle verification had {factor:.2f}× wall-clock margin under the 600 s limit. The archived B and C reports belong to Round 0. I read the B report before editing. The new checks reuse and extend the prior test harness. This is Role A self-verification, pending independent Role B review.

## Biomedical system and scope

The three in-place methods still feed the unchanged four-level image conditioning branch. The upstream checkout at {spec['head_sha']} supplies BrainMoEMulti, the subject projection, residual mixers, expert-choice routing, time and latent-query attention, and the Gaussian visual-space kernel. PROVENANCE.md records the source lines and adaptations. All four frozen Python modules have their archived starter hashes. This offline engineering phantom uses synthetic parameters and data. It measures recovery and propagation into a fixed model. It does not establish clinical performance or replicate pretrained reconstruction scores.

* Each voxel has two signed sensitivities. A 72-event localizer constrains these while its own response depends nonlinearly on all earlier drives. In three independently ordered 48-event runs each identity has one field and three different histories. An error before an epoch switch can suppress subsequent events even across censored observations. The three vascular response classes integrate the adapted amplitudes.
* An independent acquisition clock selects one of two navigator trajectories in each segment. Each readout conserves the summed signal across paired planes. Near half mixing, the tissue difference becomes weakly observed. The mixed signal includes old response tails. Drift, correlated physiology, thermal noise and unmarked 24-voxel faults enter after mixing. Tissue BOLD is evaluated before mixing, even at damaged slabs. Navigator labels are latent nuisance variables.
* The six error axes cover tuning, field, spatial differences, adaptation, tissue BOLD and frozen conditioning. Gains that compensate for poor calibration can lower observed residuals and still distort state and tissue signal. Shrinking fields toward their prior can remove edges and change expert selection. Each subject also requires exact tracker offsets. Both pooled and maximum regime limits apply. Resource gates include the actual two-core Docker budget, the 3072 MiB summed peak RSS check and per-call deadlines. There is no online information restriction.
* The scorer holds truth in the parent, uses independent frozen code, checks syntax and probe state, hashes inputs, tests recovery under map reversal, and replays the first subject after the others. The parent parses bounded JSON metadata and typed array bytes from the worker. The shared root container assumes cooperative code. No claim of process-level security isolation is made.

## Evidence of replay

The original winning job ended in 1798612418, trial rVrnb9X. I reconstructed the edits from its recorded trajectory in a-controls/r0_winner. The archived verifier returned 1.0 and all 24 subject records and regime means match the saved Harbor results exactly. The same three installed source files, including fmri_recovery.py with SHA-256 {digest(a/'a-controls/r0_winner/fmri_recovery.py')}, were graded on Round 1. They passed the interface, frozen graph and determinism checks and returned all 36 sets of scores. The old linear GLS treats each event as independent of its history and assumes the tissue index is also the scanner index. Neither assumption holds under the revised observation equations.

## Reference

The oracle whitens retained rows with their actual time gaps and eliminates nuisance directions. It initializes slab faults from pooled prediction residuals and adds their individual readout amplitudes to the fit. A second calibration pass tests the localizer residuals after subtracting the estimated adapted and mixed tissue signal. This reduces confusion between segment transitions and transient scanner faults. Vascular kernels for the paired projections act before spatial precision weighting. Navigator initialization uses sum and difference powers. Later fits compare candidate mixing changes jointly across segments. The tracked run supplies an anchor for full-epoch registration. Matrix-free Gauss–Newton steps propagate perturbations forward through the saturation memory and backward through its transpose. Block-preconditioned conjugate gradients update tuning and later the shared fields with a full field covariance penalty.

The mechanism check in results/r1/final/mechanisms.log recorded 15 ExpertRouter, four DiffuseTimeRouterAttn, 16 DiffuseSpaceRouterCrossAttn and four DiffuseRouter calls. Permuting fields and removing latent queries changed conditioning by over 86% each. Independent Cartesian versus polar pRF, tissue response and state errors stayed below 4e-15. Directional derivatives agreed within 1.6e-10 relative error and absolute pair-sum residuals stayed under 2e-15. Changing a pre-switch event changed the fourth later adapted response by 0.01990 percentage points on the test drive.

## Calibration and validation

Early pilots exposed errors in registration from separately deconvolved event estimates. The nonlinear anchor fixed these. In the higher-noise pilot a two-pass estimate with frozen gains approached the target. The final acquisition uses lower thermal noise and stronger suppression to distinguish systematic bias from random measurement error. Three subjects per regime reduce the variability of the routed probe metric. Pilot logs contain exploratory settings only.

The development subject seeds are 7392051, 7392058 and 362814 plus 31 times the zero-based regime index. An initial validation with base 95082032 passed every check. Worst-regime W, X and dX margins were only 10.77%, 14.83% and 14.74%. I retained the original logs under results/r1/prelock and reclassified that cohort as recalibration (holdout). I adjusted only the three worst-regime caps from 0.050, 0.255, 0.430 to 0.0527, 0.259, 0.435. At that stage the reference, other nine caps, acquisition physics and 36 development subjects stayed fixed. The next validation with base 57143927 passed but had only 8.3% margin on worst W. Its logs are in results/r1/interim. That became the second recalibration cohort (stress). Independent residual checks on the difficult localizers showed missed slab faults and false detections. I added residual fault re-estimation to the oracle and strong control, then tightened the W limits to 0.039 and 0.0467. The two earlier validation cohorts are included below for transparency. The final unseen suite uses base 17041082 after these changes. These adjustments leave both pooled and regime limits for W tighter than their original pilot values of 0.0408 and 0.050. Each base shifts every subject seed and the component check by the difference from 7392051. It uses the same verifier function with new inputs. There are no seed-specific limits or accuracy exceptions. The two calibration suites have been rerun with the frozen final settings. A score is the mean of within-subject relative Euclidean errors. The worst score is the largest of twelve three-subject means. Remaining headroom is 100 times one minus score divided by limit. All comparisons use unrounded values.

| Lock | Metric | Limit | Dev | Margin | Holdout | Margin | Stress | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(metric_rows())}

## Docker receipts

Wall time includes interpreter startup and the full verifier, excluding installation and the public smoke check. Peak MiB is the sum of parent and worker high-water RSS. The replay has 24 subjects. Incomplete controls receive no quantitative credit.

| Run | Reward | Checks passed | Exact O subjects | Wall s | Peak MiB |
|---|---:|---:|---:|---:|---:|
{chr(10).join(map(table,runs))}

| Run | W | X | dX | State | BOLD | C |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(fmetrics(k) for k in runs if k!='replay' and not k.endswith('_repeat') and 'pooled' in read(k)['summary'])}

The strong control recovered {read("strong_competent_baseline")["summary"]["exact_O_count"]} of 36 complete offset tables. The archived submission recovered {read("r0_winner")["summary"]["exact_O_count"]}. A regime failure below counts only violations of continuous ceilings, excluding registration and interface failures.

The strong control shares nonlinear calibration, slab isolation, colored noise handling, the nonlinear gaze anchor and navigator updates. It estimates the repeated fields with population gain, computes the resulting individual histories and solves again holding those gains fixed. Its two field solves have 90 and 125 iteration budgets. The static leakage control uses the midpoint of the two navigator hypotheses throughout. The decoupled control deconvolves events separately before spatial recovery. The standalone bypass computes the full oracle and calls the real probe from a replacement forward path. It reproduces the oracle subject scores exactly but breaks the method and component contract. Nop leaves the starter intact.

{chr(10).join(regimes())}

## Reproduction

From the benchmark root run authoring/{a.name}/verify build replay dev holdout stress fresh dev_repeat fresh_repeat mechanisms {' '.join(names)}. The script records the CPU and thread caps and uses disposable offline containers with 3 GiB memory and swap limits. It writes results/r1/final/*.log and matching JSON files. Run audit.py and make_report.py to check the public manifest, the archived replay and the paired gates. Remove the image bmebench-a-{a.name}:r1 after verification. The final evidence manifest in results/r1/final covers task files, controls and the measured reports. Only this directory is authoritative for the final gates. The parent results/r1 directory holds earlier exploration and calibration evidence.
"""
(a/'A-REPORT.md').write_text(text)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
files = [p for p in t.rglob('*') if p.is_file()] + [p for p in (a/'a-controls').rglob('*') if p.is_file()]
files += [out/(k+'.json') for k in runs] + [out/(k+'.log') for k in runs+['mechanisms','build']]
files += [a/f for f in ('A-REPORT.md','A-STATUS.json','PUBLIC-HANDOFF.md','verify','make_report.py','limits.py','audit.py')]
(out/'evidence.sha256').write_text(''.join(f'{digest(p)}  {p.relative_to(base)}\n' for p in sorted(files)))
print(json.dumps(status,indent=2))
