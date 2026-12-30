from pathlib import Path
import json,hashlib
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def data(k):
    path=a/'r1-results'/k
    p=json.loads((path/'results.json').read_text())
    assert float((path/'reward.txt').read_text())==p['reward']
    return p
def fmt(row):
    return ' | '.join(f"{v['value']:.6f} ({v['headroom_pct']:.2f}%)" for v in row.values())
controls='r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop depth_only neutral_capture'.split()
def failed(p):
    return [g for g,d in p['metrics']['groups'].items() if g!='Pooled' and not all(x['passed'] for x in d.values())]
for k in controls:
    p=data(k)
    assert p['reward']==0 and all(c['passed'] for c in p['cases'][:7])
    if k in controls[:2]:assert len(failed(p))==4
assert data('recovery')['reward']==1
assert data('r0_winner')['counts']['pass']==7
oracles=['oracle','repeat','fresh','fresh-repeat','final']
runs=[data(k) for k in oracles]
assert all(p['reward']==1 and p['counts']['pass']==27 for p in runs)
digests=[p['metrics']['output_sha256'] for p in runs]
assert digests[0]==digests[1]==digests[4] and digests[2]==digests[3] and digests[0]!=digests[2]
headroom=[d['headroom_pct'] for p in runs for x in p['metrics']['groups'].values() for d in x.values()]
worst=max(p['metrics']['caller_sec'] for p in runs)
assert min(headroom)>=15 and max(headroom)<=24 and worst*4<470
for line in (a/'frozen-r1.sha256').read_text().splitlines():
    h,f=line.split()
    assert sha(a/f)==h
assert (a/'recovery.log').read_text().endswith('All 52 archived score records match the trial\n')
fresh=(a/'validation.seed').read_text().strip()
report=f"""# Role A · Round 1 · T05_CSB

Task `{a.name}` is ready for independent Role B verification. The graph component, its MIT notices, portable scalar alignment and the inherited chromosome representation are unchanged. This single CPU-only task uses the compbio-gpu ARM64 base. The archive and prior Role B and C reports refer to Round 0.

## What changed

Round 0 could be solved with independent, uniformly sampled long molecules and two previous founder columns. The new assay adds measured interval depth in two local haplotype bins, inherited losses and gains, unknown sample-specific label switches and noisy endpoint tags. Selection depends on every assayed junction on the same chromosome. After a split the sites instead sample independently under local capture weights. A tag concerns the final physical origin even if sequencing aliases that allele. Local scaffold uncertainty now connects distant sites across different molecules. A phase reset discards orientation information without allowing a change in the transmitted chromosome.

The hard physical constraints are the four founder paths and intact child transmissions, one junction per chromosome, interval copies fixed by inheritance, and conservation of expected copy signal across the two bins. The driver still aligns every template and observation with the bundled graph and routes sequence evidence only through the same pairs. The private provenance record identifies the upstream breakpoint, genotype, depth and Poisson emission code. The phased depth and pedigree law is a synthetic research extension. These scores have no clinical validation.

The binary reward requires four losses both pooled and in each of four disjoint groups. The pooled limits are tighter than the average group limits. An individually optimal genotype can conflict with the same family paths used for phase. Conditional cis probabilities are scored at truth heterozygotes regardless of the calls. The 16,000 records are shuffled with equal group sizes. The private groups stress repeat indels, heavy clipping and splits, child-enriched coverage, and parent-enriched coverage respectively. Groups include missing depth and local label resets. The public smoke checks only shapes and elementary probability invariants.

## Recovery proof

The recovered source is `a-controls/r0_winner/src/graph.cpp` with SHA-256 `{sha(a/'a-controls/r0_winner/src/graph.cpp')}`. The script `check-recovery` reproduced the archived edits, compared source bytes, ran the old verifier in Docker and matched all 52 metric records of trial 8iDMRwp at 1.0. See `recovery.log` and `r1-results/recovery`. The identical graph file compiled against the extended driver, completed all seven integrity, build, replay, resource and format checks, and failed every one of the 20 Round 1 accuracy tests.

## Controls on the frozen verifier

All controls install in a clean container. Every row uses the same 16,000 records and scoring script. The table reports pooled losses. The failure count excludes the pooled group.

| Control | Reward | Checks passed | Regimes failed | GErr | GBrier | Path | Cis |
|---|---:|---:|---:|---:|---:|---:|---:|
"""
for k in controls:
    p=data(k)
    assert all(c['passed'] for c in p['cases'][:7])
    vals=' | '.join(f"{v['value']:.6f}" for v in p['metrics']['groups']['Pooled'].values())
    report+=f"| {k} | {p['reward']:.1f} | {p['counts']['pass']}/27 | {len(failed(p))}/4 | {vals} |\n"
report+="""
The strong control integrates all founder states, capture, split, sequence errors, endpoint labels and depth together. It marginalizes the two label assignments within each sample-site while allowing a new phase set at every site. It preserves multi-site sequence linkage and the same decision rule as the reference. Its measured scores and signed headroom follow.

| Group | GErr | GBrier | Path | Cis |
|---|---:|---:|---:|---:|
"""
for g,d in data('strong_competent_baseline')['metrics']['groups'].items():report+=f'| {g} | {fmt(d)} |\n'
report+=f"""
The decoupled control performs sequence-based family genotyping with a block-wide transmission choice and independent site likelihoods. The standalone control installs and exercises an external executable. The verifier compiles only the immutable dependencies and the graph source in a new directory, so that executable cannot replace the graph path. The nop control leaves the starter intact. Two additional ablations remove sequence information or set capture weights to unity while preserving the other observations. The uniform-capture variant passed 23 of 27 checks. The pooled cis limit and the cis limits in groups 1, 2 and 3 rejected it. Removing sequence evidence lost all 20 accuracy checks.

## Reference calculation and verification

The reference sums over single-indel placements on the graph paths. For a fixed pair of transmissions it maintains two founder columns and four scaffold bits. The transition factors into four binary changes. A forward filter and deterministic backward draws give joint family paths. The caller uses 512 draws, smooths conditional pair frequencies and iteratively aligns whole chromosome labels for a joint genotype and path loss. This is an approximate decision rule. No reported score is an exact Bayes bound.

An independent small-case check enumerates all 4,096 founder triples per transmission, all sample scaffold histories and the individual split origins. With and without span-two links the maximum discrepancy of the last-state probabilities and relative log evidence was below 1.1e−14. The maximum first-column frequency error across 100,000 draws per case was 0.00368. See `a-controls/check-r1.cpp`, `check-r1` and `audit-r1.log`. The starter and reference passed the smoke check.

Calibration used development seed 47182053 and a separate pilot at 582102. The thresholds, verifier and reference were frozen before drawing fresh seed {fresh}. Validation changed only random seeds (boundary seed {int(fresh)+2}). The contract then received wording clarifications about branch lengths and interval copies. The final rebuilt image reproduced the original development stdout. The table shows measured losses and 100 × (1 − loss / ceiling). Decisions use unrounded losses.

| Seed set | Group | GErr | GBrier | Path | Cis |
|---|---|---:|---:|---:|---:|
"""
for k in ['oracle','fresh']:
    for g,d in data(k)['metrics']['groups'].items():report+=f'| {k} | {g} | {fmt(d)} |\n'
report+="""
| Run | Reward | Caller seconds | Full stdout SHA-256 |
|---|---:|---:|---|
"""
for k,p,h in zip(oracles,runs,digests):report+=f"| {k} | 1.0 | {p['metrics']['caller_sec']} | `{h}` |\n"
report+=f"""
All 27 checks passed in every reference run. Observed loss headroom ranges from {min(headroom):.2f}% to {max(headroom):.2f}%. The slowest reference caller took {worst:.3f} s of 470 s ({470/worst:.2f}×). The final end-to-end Docker run including generation, compilation and scoring took 42.770 s of 600 s (14.03×). See `final-dev-r1.log`. These measurements apply to the tested seeds and machine.

## Reproduction and handoff

From this directory use `./run-r1 build`, then `./check-recovery`, `./check-r1`, `./run-r1 oracle oracle`, `./run-r1 oracle fresh {fresh}`, and `./run-r1 NAME NAME` for each control in the table. The harness caps the container at two CPUs, sets the four requested thread variables to two and disables networking. Every run uses automatic container removal with a cleanup trap. Only the task-specific temporary build was used. The private `r1-results/` directory contains reward files, check details, timings, stdout hashes and all group metrics. Pre-freeze pilots are separate in `r1-pilots/`. The blind handoff contains only public files and their hashes.

All 32,000 scored input blocks and both boundary batches also passed an independent input bounds audit. The public manifest was checked against the task and the scalar engine and original graph prefix against the pinned component. See `format-r1.log`, `handoff-r1.py` and `audit.py`.

A clean staged build excludes extra workspace sources and prebuilt artifacts. Runtime isolation here is the standard offline Docker setup with resource limits, not a general sandbox against arbitrary hostile native code. Task restrictions on file access and the implementation boundary remain part of the contract. No accelerator, downloads or external datasets are required.
"""
report=report.replace('with resource limits, not a general sandbox against arbitrary hostile native code.', 'with resource limits. This does not establish isolation against arbitrary hostile native code.')
(a/'A-REPORT.md').write_text(report)
status=json.loads((a/'r0-backup/A-STATUS.json').read_text())
status.update(status='ready_for_b',round=1,
    real_system_mechanisms=['partial-order graph alignment and labeled sequence paths',
    'allele-selective molecule capture, splitting and phased endpoint tags',
    'haplotype-binned copy depth with scaffold switches',
    'intact Mendelian transmission and conditional cis calibration'],
    wrong_controls_failed=sum(data(k)['reward']==0 for k in controls),
    strong_baseline_failed_regimes=len(failed(data(controls[1]))),
    control_rewards={k:data(k)['reward'] for k in controls},
    r0_recovery_reward=data('recovery')['reward'],
    oracle_rewards={k:p['reward'] for k,p in zip(oracles,runs)},
    deterministic_replay=True,development_seed=47182053,validation_seed=int(fresh),
    regimes=4,scored_blocks=16000,continuous_checks=20,oracle_headroom_pct=[min(headroom),max(headroom)],
    caller_worst_seconds=worst,caller_runtime_margin=round(470/worst,2),
    verifier_sha256=sha(t/'tests/verify.py'),contract_sha256=sha(t/'environment/CONTRACT.md'))
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
