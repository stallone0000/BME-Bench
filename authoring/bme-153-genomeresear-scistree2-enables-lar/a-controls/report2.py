"""Build the private report only after checking all Docker evidence."""
from audit2 import *
import subprocess
a=here.parent
subprocess.run([sys.executable,'-B',str(here/'audit2.py')],check=True)
dev,fresh=map(result,oracles)
runs=oracles+[x+'_repeat' for x in oracles]
margins=[v[2] for obj in (dev,fresh) for v in headroom(obj).values()]
ratio=min(resource(result(k))[1] for k in runs)
native=min(resource(result(k))[3] for k in runs)
s="""# Role A verification · Round 2

## Scope

One offline Linux ARM64 task couples native tree search, atlas reconstruction and serial estimation. The grounded components are mapped to the upstream pin in `PROVENANCE.md`. The starter retains the native tree, likelihood, matrix, NJ and NNI code plus the read-processing modules. The reference restores missing-aware distances, ancestral and ordinary rooted SPR, pruning and subtree rerooting. Its read likelihoods account for per-cell dropout and amplification, allelic skew and site artifacts. The inferred tree constrains both singlet calls and doublet decomposition. Native output substitution must change the final atlas topology. The single-cell and native stress cases and their objectives remain in force.

The serial assay is a synthetic extension. Its kinetics, fragment contributions and reagent budgets are benchmark conditions without clinical validation. Both lesions draw from the same true lineages. Only index influx and burden are scored. A persistent background founder can change independently and contributes through a separate washout recurrence. Both fractions are generated at every site, before indexing by the policy. Draw positions determine the mixture coefficients. Each marker has three aliquots per series across both fractions. A dropped measurement spends an aliquot. Any later request after depletion consumes a slot and returns zero. Thus the 96 slots across a series can use all 96 aliquots only with feasible allocation. The evaluator propagates the irreversible reported burden on every locus from the locked singlet matrix and one conserved simplex vector. Draws 9–12 have a separate burden ceiling to measure the consequences of earlier spending and reporting.

The reference uses conditional variance to choose a panel and allocates slots using remaining inventory, founder uncertainty and noise. For each retained history it integrates over both possible founders using the distinct mutation signatures on the chosen probes. Eight clades induce at most nine signatures by nesting or disjointness. This keeps joint likelihood evaluation bounded even on the large atlas. The monitor uses a robust binomial likelihood and stratified sampling of history and founder pairs. The alternative policy in the strong control propagates the full joint Markov distribution over founder pairs and substitutes posterior means for the three continuous states. It uses the known mixture coefficients, exact conditional binomial likelihood, renewal, background persistence, two fractions, inventory and noise-aware adaptive allocation. Both use the same native and atlas reference.

## Historical replay and validation

The winning attempt exported no workspace. `a-controls/r1_winner/recover.py` extracts its workspace edits in execution order from the recorded trajectory. The trajectory hash, installer, eight resulting source files and checksums are preserved with the original verifier result. The archive replay earned 1.0 on 39/39 cases. Every quality score and all 18 response transcript digests agreed with the original trial. The Round 2 run uses the identical installer and message interface. All structural gates and all six native and atlas measures still pass. The changed physical measurements and spending constraints produce the failures below.

The task manifest in `a-controls/logs/round2/freeze.sha256` was created before the fresh offsets in `seeds2.json`. Only these offsets differ in `validation2/`. Both suites retain 14 reference read cohorts and nine reference native matrices. Four additional atlas replicates and one heterogeneous native matrix use new seeds in validation. All design calibrations, trajectories and measurements are regenerated. Each suite scores 18 × 4 × 24 × 12 = 20,736 updates, plus a full replay on the clean atlas. These validation results apply to two finite suites sharing a regression bank. Independent review of the new physical model remains with Role B.

## Doublet regression

The first validation suite passed every serial limit in both runs but failed the mixture limits. One artifact-rich replicate had nine detected doublets out of ten. That suite became a calibration regression. Its seed map, verifier, pre-fix solution, manifest and logs are in `a-controls/calibration/r2a/`. A diagnostic using the starter search found the weakest positive repeatedly supported a pair, just below the original one-fit threshold. The reference now also accepts evidence for a doublet that persists through two successive atlas fits, with penalties for the number of possible parental pairs and overdispersion. No metric or threshold changed. The repaired implementation recovered all ten doublets and lowered the affected cohort’s mixture loss from 0.117505 to 0.049922 against 0.066. The complete regression suite passed 39/39 with margins from 16.72% to 22.74%. It is listed separately from the fresh validation evidence. The final seed offsets were drawn after freezing the repair. The five controls use exactly the same development verifier. The original winner, bypass and untouched starter ran independently of the reference. The two controls that use the reference atlas were rerun after the fix.

## Docker controls

Each row maps to `a-controls/logs/round2/<label>/` with the verifier record, text reward and run log. The case counts include the pooled serial limits and all four regime limits. The table reports pooled RMSE.

| Label | Reward | Cases passed | Influx | Burden | Late burden | Failed regimes | Native gate |
|---|---:|---:|---:|---:|---:|---:|---|
"""
for label in controls+oracles+['regression']:
    obj=result(label)
    m=obj['axes']
    s+=f"| `{label}` | {obj['reward']} | {obj['counts']['pass']}/39 | {m['pooled']['influx']:.6f} | {m['pooled']['burden']:.6f} | {m['pooled']['late']:.6f} | {sum(not m[k]['passed'] for k in modes)}/4 | {'pass' if obj['invariants']['native'] else 'fail'} |\n"
s+="""
The static policy uses the full reference atlas. It rotates four groups, uses every aliquot and fits both founders independently per draw under steady-state mixing. The standalone control uses Python average linkage with clade-constrained calls and the starter monitor. The nop retains the complete starter. All five controls completed the serial protocol. No forced exception, malformed response or deliberate timeout is involved.

### Strong baseline against all regime ceilings

| Regime | Influx | Limit | Burden | Limit | Late burden | Limit |
|---|---:|---:|---:|---:|---:|---:|
"""
for k in modes:
    r=result(controls[1])['axes'][k]
    s+=f"| {k} | {r['influx']:.6f} | {r['limits'][0]} | {r['burden']:.6f} | {r['limits'][1]} | {r['late']:.6f} | {r['limits'][2]} |\n"
s+="""
## Six axes and 27 quality limits

For ceilings the margin is 100 × (1 − observed / limit). For the two positive likelihood advantage floors it is 100 × (1 − limit / observed). Extreme denotes the least favorable individual case. The evaluator uses unrounded numbers. Exact structural checks and resource budgets are separate.

| Measure | Limit | Development | Margin | Fresh | Margin |
|---|---:|---:|---:|---:|---:|
"""
for key,(limit,d,dh) in headroom(dev).items():
    lim,v,vh=headroom(fresh)[key]
    assert lim==limit
    s+=f'| {key} | {limit} | {d:.6f} | {dh:.2f}% | {v:.6f} | {vh:.2f}% |\n'
s+="""
## Runtime and repeatability

| Run | Verification seconds | Budget / time | Native seconds | Budget / time | Max child GiB |
|---|---:|---:|---:|---:|---:|
"""
for name in runs+['regression']:
    wall,r,eng,eratio,mem=resource(result(name))
    s+=f'| {name} | {wall:.3f} | {r:.2f}× | {eng:.3f} | {eratio:.2f}× | {mem:.4f} |\n'
s+="""
The 1500 s verifier budget includes a clean rebuild and all sessions. It was increased from 1200 s for the doubled stream length and two-fraction measurements. Build, aggregate direct and single-session caps are 320, 240 and 120 s respectively to accommodate shared host contention. The two-CPU and 4096 MiB allocation, 3 GiB peak child gate and agent budget are unchanged. The repeated runs agree on quality scores, every case and reply digests after excluding time and RSS. The private contract check compares all 27 table entries with the verifier constants. The private audit recomputes aggregates and checks the full control matrix. The analytic assay check covers all three state recurrences, depletion after assay failure, position-dependent mixing, reset, committed losses and malformed replies. The public smoke remains the two tiny format fixtures. The anonymity scan includes decompressed NPZ content, solution and tests. Public file hashes are in `PUBLIC-HANDOFF.md`.

## Reproduction

Use the benchmark root and the installed ARM64 base image. Each invocation isolates the control in a disposable offline container with a two-CPU quota and explicit BLAS, OpenMP, MKL and Torch thread limits.

```bash
"""+f"id={a.name}\n"+"""c=authoring/$id/a-controls
docker build -t bmebench-a-$id:r2 tasks/$id/environment
python3 -B "$c/prepare2.py"
bash "$c/check2.sh"
for label in archived r1_winner strong_competent_baseline decoupled_or_static standalone_bypass nop
do
  "$c/run2.sh" "$label"
done
for label in regression dev fresh dev_repeat fresh_repeat
do
  "$c/run2.sh" oracle "$label"
done
python3 -B "$c/integrity2.py"
python3 -B "$c/limits2.py"
python3 -B "$c/audit2.py"
docker rmi -f bmebench-a-$id:r2 || true
```
"""
(a/'A-REPORT.md').write_text(s)
old=json.loads((here/'r1-status.json').read_text())
status={k:old[k] for k in ('task_id','subdomain','stack','gpu_required','repo_url','commit_sha','real_system_mechanisms')}
status.update(status='ready_for_b',round=2,wrong_controls_failed=len(controls),strong_baseline_failed_regimes=4,
              regression_reward=result('regression')['reward'],replay_r1_reward=result('archived')['reward'],r1_winner_reward=result('r1_winner')['reward'],
              oracle_rewards={k:result(k)['reward'] for k in runs},
              oracle_headroom_pct=[round(min(margins),3),round(max(margins),3)],
              min_runtime_factor=round(ratio,3),min_native_runtime_factor=round(native,3),
              controls={k:result(k)['reward'] for k in controls},quality_axes=6,continuous_locks=27,
              validation='All 20736 draws plus 4 atlas replicates and 1 native replicate freshly seeded. Shared bank of 14 atlas and 9 native cases.')
status['real_system_mechanisms']+=['independent_background_lesion_with_washout','fraction_specific_mixing_and_finite_aliquots','late_burden_ceiling']
(a/'A-STATUS.json').write_text(json.dumps(dict(status=status.pop('status'),round=status.pop('round'),**status),indent=2)+'\n')
