"""Generate the private quantitative record directly from the verifier logs."""
from audit import *
from subprocess import run
run([sys.executable,'-B',str(here/'audit.py')],check=True)
dev,fresh=map(result,oracles)
a=here.parent
s="""# Role A · Round 1 verification

## Scope and grounding

This is one offline ARM64 task on the compbio-gpu image, using two CPUs and 4096 MiB. The upstream pin and file map are recorded in `PROVENANCE.md`. The native source tree, probability interface and atlas CLI come from the archived task. The reference implementation restores rooted SPR, ancestral moves, rerooting and missing-aware distances, then uses the native search with cell-specific dropout and amplification calibration, site error and artifact filtering, and chromosome-aware doublet decomposition. The prior review's conversion of named NJ output to 1-based numeric warm starts is preserved.

The new serial plasma model is an authored synthetic benchmark extension. It uses the reference as a diploid-equivalent genotype atlas. Its numerical parameters are test conditions and have no clinical validation. Each founder belongs to a true singlet lineage. Founder changes, partial renewal, lagged plasma composition, dilution and sequencing noise interact. The monitor never receives the hidden tree, the physical state, the unrequested counts or a future draw. It commits a 32-probe panel, chooses eight probes per draw and returns a simplex vector on the locked predicted singlets. All sites share this one mass vector. The verifier advances reported burden itself, so the accumulated consequences of early calls cannot be rewritten.

The reference monitor diversifies the panel using predicted variance reduction and allocates each draw conditionally. It maintains multiple possible lineage histories through both state recurrences, integrates the two possible marker emissions under a binomial likelihood, then resamples histories. The only public smoke fixtures are the original small native and atlas checks. The process harness exposes no hidden examples.

## Evidence and independence

The source of the winning second attempt is preserved under `a-controls/r0_winner/`. The historical run exported no workspace. `recover.py` extracts the successful edit blocks in order from the recorded command log. `source.sha256` identifies that log, `install.sh` replays the edits, and `source/` with `files.sha256` records the resulting nine edited files. On the archived task the replay earned 1.0 on 26/26 cases. Every reported quality metric matched the recorded trial. Only execution time differed. On the new task it inherits the working default monitor. All native, atlas and protocol checks still pass. All four serial regimes and their aggregate fail quantitatively.

The tests extend the prior independent verifier. The new serial evaluator still needs Role B review. Two preliminary validation draws passed 37/37 twice each. Their high-missingness native tree errors varied enough to miss the margin target. Both draws are now calibration evidence (`a-controls/logs/oracle_fresh` and `a-controls/logs/final/oracle_fresh`). The first had 10.10% worst tree margin and 24.24% mean advantage margin. After changing the ceiling from 0.575 to 0.610 and the advantage floor from 0.155 to 0.158, the second had 9.70% worst and 14.17% pooled tree margins. We kept all three sparse replicates, including the hardest one, in every final suite. This expanded the direct bank to ten matrices. Its final tree ceilings are 0.490 and 0.680 and advantage floors are 0.162 and 0.104. All atlas and monitoring limits and the solution stayed unchanged. The previous validation seed maps remain in `a-controls/calibration/`.

The final solution, workloads and thresholds were frozen before generating new validation offsets. See `a-controls/logs/round1/freeze.sha256`, `validation_seeds.json` and `prepare_validation.py`. Both suites share 14 fixed single-cell stress references and nine fixed native matrices. Each adds four independently sampled single-cell cohorts and one independent heterogeneous probability matrix. All plasma observations and founder histories are regenerated for validation. Each suite contains 18 × 4 × 12 × 12 = 10,368 scored draws plus a monitor replay. The stress bank is shared across suites. The reported margins measure the published aggregate and worst-case locks on these two suites. They do not guarantee the same margins on arbitrary new populations.

## Discrimination

All runs used isolated `docker run --rm --network=none --cpus=2 --memory=4g` containers. Each label maps to `a-controls/logs/round1/<label>/results.json`, `reward.txt` and `run.log`. The detailed logs include every case, monitor transcript digests and all component losses.

| Label | Reward | Cases passed | Influx RMSE | Burden RMSE | Failed serial regimes | Native path |
|---|---:|---:|---:|---:|---:|---|
"""
for label in controls+oracles:
    obj=result(label)
    m=obj['axes']
    s+=f"| `{label}` | {obj['reward']} | {obj['counts']['pass']}/39 | {m['pooled']['influx']:.6f} | {m['pooled']['burden']:.6f} | {sum(not m[k]['passed'] for k in modes)}/4 | {'pass' if obj['invariants']['native'] else 'fail'} |\n"
s+="""
The strong baseline uses the complete reference native and atlas implementation, a D-optimal panel, adaptive noise-aware sensing, a persistent founder prior, the known renewal and lag, a binomial posterior and a single estimated history. The static control also uses the complete atlas. It takes distinct high-yield common probes and fits each library independently. The bypass uses Python average linkage with clade-constrained calls. The nop uses the untouched starter. No control is forced to exit, skip a required reply or emit invalid data.

| Regime | Strong influx | Limit | Strong burden | Limit |
|---|---:|---:|---:|---:|
"""
for k in modes:
    r=result(controls[1])['axes'][k]
    s+=f"| {k} | {r['influx']:.6f} | {r['limits'][0]} | {r['burden']:.6f} | {r['limits'][1]} |\n"
s+="""
## Six quality axes

The table covers every pooled and worst-case continuous limit. Headroom is 100 × (1 − observed / limit) for ceilings and 100 × (1 − limit / observed) for positive floors. The advantage locks are floors. The other locks are ceilings. Exact invariants and resource limits are separate gates. The verifier compares full precision values.

| Measure | Limit | Development | Margin | Fresh | Margin |
|---|---:|---:|---:|---:|---:|
"""
for key,(limit,d,dh) in headroom(dev).items():
    _,v,vh=headroom(fresh)[key]
    s+=f'| {key} | {limit} | {d:.6f} | {dh:.2f}% | {v:.6f} | {vh:.2f}% |\n'
s+="""
## Determinism and resource checks

| Run | Verifier seconds | Budget / time | Native seconds | Budget / time | Max child GiB |
|---|---:|---:|---:|---:|---:|
"""
runs=oracles+[x+'_repeat' for x in oracles]
for name in runs:
    wall,ratio,eng,eratio,mem=resource(result(name))
    s+=f'| {name} | {wall:.3f} | {ratio:.2f}× | {eng:.3f} | {eratio:.2f}× | {mem:.4f} |\n'
s+="""
The 1200 s verifier budget includes the clean native rebuild and all interactive sessions. The 200 s direct budget covers all ten native benchmark calls. Both budgets account for the expanded suite and host contention. The repeated runs agreed exactly on every quality value, per-case result and reply transcript digest after excluding time and RSS. `a-controls/audit.py` independently recomputes the aggregates and checks the bounds and negative controls. `test_protocol.py` checks the two physical recurrences against a hand-computed trajectory, plus ordering and malformed submission rejection. The anonymity scan covers public files including decompressed NPZ contents, tests and solution. The final Docker tag was removed after the audit (see `a-controls/logs/round1/cleanup.log`). The public-only manifest is in `PUBLIC-HANDOFF.md`.

## Reproduction

From the benchmark root run the following with the authorized base image installed.

```bash
"""+f"id={a.name}\n"+"""c=authoring/$id/a-controls
docker build -t bmebench-a-$id:r1 tasks/$id/environment
python3 "$c/prepare_validation.py"
for run in original r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop oracle_dev oracle_dev_repeat oracle_fresh oracle_fresh_repeat
do
  "$c/replay.sh" "$run"
done
python3 -B "$c/audit.py"
docker rmi -f bmebench-a-$id:r1 || true
```
"""
(a/'A-REPORT.md').write_text(s)
status=json.loads((here/'r0-status.json').read_text())
margins=[r[2] for k in oracles for r in headroom(result(k)).values()]
status.update(status='ready_for_b',round=1,wrong_controls_failed=5,strong_baseline_failed_regimes=4,
              replay_r0_reward=1.0,r0_winner_reward=0.0,oracle_rewards={k:result(k)['reward'] for k in runs},
              oracle_headroom_pct=[round(min(margins),3),round(max(margins),3)],
              min_runtime_factor=round(min(min(resource(result(k))[1::2]) for k in runs),3),
              controls={k:result(k)['reward'] for k in controls},quality_axes=6,
              validation='Fresh 4 atlas + 1 engine replicate and 10368 draws, with 14 atlas + 9 engine fixed regression cases.')
status['real_system_mechanisms']+=['immutable_patient_panel_and_causal_probe_budget','serial_founder_renewal_plasma_lag_and_simplex_conservation']
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
