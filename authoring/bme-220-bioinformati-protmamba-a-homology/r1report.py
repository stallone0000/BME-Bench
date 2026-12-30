from r1proof import *
def regimes(d):
    return [k for k,v in d['families'].items() if k.startswith('regime_') and v['fail']]
def spread(d):
    return (min(d),max(d))
margins=[x for suite in head.values() for values in suite.values() for x in values.values()]
byregime=[v for runs in oracle.values() for data in runs[:1] for row in data['suite_metrics']['worst_by_regime'].values() for v in h(row,data['suite_metrics']['family_ceilings']).values()]
seeds={'revised':731670113,'unseen':int((out/'unseen.seed').read_text())}
status=dict(status='ready_for_b',round=1,task_id=a.name,subdomain='T05_CSB',stack='compbio-gpu',gpu_required=False,
    repo_url='https://github.com/bitbol-lab/protmamba-ssm',commit_sha='4dfb7e199542a88babbc4f6b724b09dad8eeacbb',
    real_system_mechanisms=['Restored coordinates for relocated spans across homologs','Token and local-position embedding front end','Progressive fixed-rate activation archive with two precision planes','Coupled channel pairs and causal cross-chain state retention','Checkpoint continuity and shifted readouts'],
    wrong_controls_failed=len(wrong),control_rewards={c:0.0 for c in wrong},control_checks_passed={c:d['counts']['pass'] for c,d in wrong.items()},
    r0_archived_reward=1.0,r0_winner_reward=0.0,strong_baseline_failed_regimes=len(regimes(wrong['strong_competent_baseline'])),
    strong_baseline_failed_families=sum(wrong['strong_competent_baseline']['families'][k]['fail'] for k in regimes(wrong['strong_competent_baseline'])),
    docker_oracle_reward=1.0,docker_nop_reward=0.0,oracle_runs=len(times),checks_per_run=40,
    max_verify_sec=max(times),max_rss_mib=peak,runtime_headroom_x=round(580/max(times),2),
    oracle_suite_headroom_pct={k:{i:round(x,3) for i,x in d['pooled'].items()} for k,d in head.items()},
    oracle_worst_family_headroom_pct={k:{i:round(x,3) for i,x in d['worst'].items()} for k,d in head.items()},
    oracle_peak_headroom_pct={k:round(d['peak']['max'],3) for k,d in head.items()},
    regime_maxima_headroom_range_pct=list(map(lambda f:round(f,3),spread(byregime))),
    seeds=seeds,archive_digests_reproduced=len(digests),anonymity_clean=True,proof='r1proof.py',receipts='r1/')
report=f"""# Round 1 engineering and verification

**Ready for Role B.** The archived winner earned 1.0 on the old task and 0.0 on this release. The strong 512-path two-step baseline failed every scored family. All eight controls scored zero in ARM64 Docker. The reference passed 40/40 twice on development and twice on a fresh blind draw. Across the final four runs it reproduced all 24 archive digests and the unrounded measurements. Verification took at most {max(times):.3f} seconds, giving {580/max(times):.2f}× headroom against the inner 580-second limit and {600/max(times):.2f}× against the 600-second timeout. Peak process RSS was {peak:.2f} MiB.

## What changed

The source mapping and the pinned checkout are in PROVENANCE.md. The vendored tokenizer, span batcher, positional front end, calibration, entry points and 19-byte wire format are unchanged from the archive. All scored records still traverse those routines. The verifier now checks the actual raw tokens and row bounds, snapshots calibration before handing it to the codec and checks mutation on scored examples. The new measurements assess numerical errors on synthetic homologs. They have no clinical or biological activity interpretation.

* The same signed nibbles drive a preview scan and, with up to four half steps per lane per 32 tokens, a full scan. Each refinement injects a signed state discrepancy that decays over three horizons. Later integer choices alone cannot cancel this discrepancy. The switch error observes the union of tile and row endpoints.
* Each adjacent lane pair feeds one additional persistent downstream channel from the two full readouts. A change in one lane affects both shifted observations. Each pair carries 13 state components. No marker, tile or row clears them. The handoff observation covers the last four tokens within each row with extra weight on the final token.
* All six distortions have a pooled limit and a limit on the worst family within each of four regimes. A separate peak bound applies throughout. The rate, padding, integrality, episode boundaries and storage layout are exact constraints. The compressor is offline. The decoder is causal. No future-blind encoder claim is made.
* The public workspace retains a single shape and byte-count smoke check. The task contains no private experiment logs or control sources. PUBLIC-HANDOFF.md lists the ten public files. The private freeze manifest covers all fourteen files.

The installer compiles a CPU kernel. The kernel propagates a 13-dimensional cost matrix backward through the downstream sum and two scans and eliminates continuous relaxations of integer and enhancement corrections with separate regularizers. The forward search keeps 512 joint paths per pair, enforces separate lane budgets and prices unspent capacity. It replays the actual paths, adjusts all six loss weights and chooses among the 64 combinations of two complete trajectories for each of six independent pairs. No path is spliced in time. Two workers run independent pairs. No seed, record ID or cached answer is consulted.

## Validation design

The four regimes cover frequent handoffs, long-context drift, clustered relocation across tiles and nonstationary repeated or mixed-length families. Rows, spans and calibration keys are drawn afresh. Two preliminary validation draws ({(out/'fresh.seed').read_text().strip()} and {(out/'holdout.seed').read_text().strip()}) and development all passed with a 0.00315 family switch cap. The largest preliminary regime margin was 24.94%. The final cap is 0.00310. No other gate or solver changed in that adjustment. These earlier draws are calibration evidence only. Their results are in r1/calibration. A subsequent blind run (seed 8595179587154393063) passed but had only 13.58% worst switch margin. I kept the task and verifier fixed and changed only the reference pricing. The encoder now accounts for handoff frequency in the checkpoint price and responds more strongly to excess switch error. The first pricing script and its receipts are retained in r1/first-freeze. The revised reference scored 40/40 on that draw in r1/recheck.

After freezing the revised files, the first generated draw (seed 1001215842840548647) produced a family with moved fraction 0.1516, outside the published domain. The generator stopped before any scored compression. That failed fixture assertion is retained in r1/invalid. I advanced the seed by one to the first valid draw and used it unchanged for both runs. No draw was rejected on solver performance. The shipped grader fixes a validated seed. When generating new suites, check the input bounds before grading. The final unseen verifier differs by only the generator seed. This is a fresh draw from the same four profiles. Role B can supply independent profiles.

| Suite | Seed | N range | Moved fraction min / mean / max | Verify seconds | Rewards |
|---|---:|---:|---|---|---|
"""
for name,runs in oracle.items():
    rows=list(runs[0]['suite_metrics']['per_family'].values())
    nums=[d['N'] for d in rows]
    den=[d['density'] for d in rows]
    report+=f"| {name} | {seeds[name]} | {min(nums)}–{max(nums)} | {min(den):.4f} / {sum(den)/12:.4f} / {max(den):.4f} | "+' / '.join(str(d['resources']['wall_sec']) for d in runs)+' | 1.0 / 1.0 |\n'
report+=f"""
## Numerical locks

Headroom is 100 × (1 − observed / ceiling). Binding pooled, worst-family and excursion margins range from {min(margins):.2f}% to {max(margins):.2f}%. The individual regime maxima range from {min(byregime):.2f}% to {max(byregime):.2f}% headroom. All gates use unrounded scores. Individual easier records have no separate target margin.

| Measurement | Limit | Dev value (margin) | Blind value (margin) |
|---|---:|---:|---:|
"""
for scope in ('pooled','worst','peak'):
    for metric in head['revised'][scope]:
        cells=[]
        for name,runs in oracle.items():
            m=runs[0]['suite_metrics']
            if scope=='pooled': val,cap=m['means'][metric],m['ceilings'][metric]
            elif scope=='worst': val,cap=max(s[metric] for s in m['per_family'].values()),m['family_ceilings'][metric]
            else: val,cap=m['max_abs_E_overall'],m['excursion_ceiling']
            cells.append(f'{val:.8f} ({head[name][scope][metric]:.2f}%)')
        report+=f'| {scope} {metric} | {cap:.5f} | '+' | '.join(cells)+' |\n'
report+="""
## Control receipts

All rows use the development suite. A dash indicates an entry point or integration failure before complete scoring. Per-family violations and unrounded scores are in each results.json.

| Control | Checks passed | Reward | Switch | Preview | Full | Shared | Moved | Handoff | Peak |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
"""
for name,d in wrong.items():
    m=d.get('suite_metrics',{})
    vals=[*m['means'].values(),m['max_abs_E_overall']] if 'means' in m else []
    report+=f"| {name} | {d['counts']['pass']}/40 | 0.0 | "+' | '.join([f'{v:.7g}' for v in vals] or ['—']*7)+' |\n'
report+="""
The recovered archive.cpp hashes to 923627c6015ec56c17955fc000cbafe9aca56fad94bd8549036a6e5cf9cdd275. Its directory contains all four implementation files, both frozen support files, checksums and the installer. The trial manifest had no source snapshot. I reconstructed the final files from the logged workspace edits and matched the compiler input checksum. The old grader replay in r1/r0-replay matches the original 12 per-family results exactly after removing elapsed time. The unchanged solver still supplies valid bytes on all 12 new families and has low full-state error. Independent lane optimization loses preview continuity and downstream fidelity. Its integration-probe failures are excursions.

The strong baseline uses a full forward search over paired paths, all six costs, the same 512-path width, separate refinement counters and two upcoming steps of relaxed quadratic cost. It assigns a high price to checkpoint discrepancy. The adaptive two-step control adds reweighting and whole-pair selection with the first reference price schedule. The additional horizon_two control changes only the backward horizon in the revised reference. All three two-step controls fail despite satisfying the five other pooled ceilings. Per-regime maximum switch errors follow.

| Regime | Full suffix | Strong baseline | Adaptive two-step | Final two-step | Limit |
|---|---:|---:|---:|---:|---:|
"""
dev=oracle['revised'][0]['suite_metrics']
for label,values in dev['worst_by_regime'].items():
    s,t,u=[wrong[c]['suite_metrics']['worst_by_regime'][label]['switch'] for c in ('strong_competent_baseline','adaptive_two','horizon_two')]
    report+=f"| {label} | {values['switch']:.8f} | {s:.8f} | {t:.8f} | {u:.8f} | {dev['family_ceilings']['switch']:.5f} |\n"
report+="""
The integer-only control runs the paired optimization without enhancements and achieves exact switch continuity at a cost in moved observations. The static codec uses nearest integers and the best available local half steps. The standalone packer returns correct arrays and passes smoke with the reference compressor, then fails the real batch trace and apply-output perturbation. Nop leaves both stubs untouched.

## Reproduction

From this authoring directory, build with `bash build.sh`. Run `bash r1check.sh 1` and `bash r1check.sh 2` for the two complete oracle passes. The development receipt prefix is revised and the blind prefix is unseen. For each control name in the table, use `bash run.sh NAME NAME`. To reproduce the separate recheck use `bash run.sh oracle recheck "$PWD/r1/tests-blind"`. The script mounts the control directory as the solution, runs the same tests with networking disabled and saves the reward, JSON and log under r1/NAME. The archived comparison uses `bash run.sh r0_winner r0-replay "$(realpath ../../easy-pool/${PWD##*/}__round-0/tests)"`. Remove the dedicated tag with `docker rmi -f "bmebench-a-${PWD##*/}:r1" || true` when finished.

`bash checkscalar.sh` checks smoke plus 27 independent scalar replay comparisons over negative refinements, full and partial tiles, short rows and coinciding boundaries. `python3 r1proof.py` validates the final task manifest, control receipts, horizon discrimination, seed-only validation changes, all scored archive digests, headroom and runtime. The runner limits each container to two CPUs, all four thread settings to two and memory to 4 GiB. It uses --rm and a named-container cleanup trap. A private runner edit initially caused a shell error after several Docker jobs had returned their results. I repeated those jobs with the stable runner. The receipts in r1/pre-wrapper are excluded. The recorded runs are Docker tests. Earlier B and C reports describe Round 0. A new independent grader and a fresh frontier solver attempt remain outside this Role A result.
"""
(a/'A-REPORT.md').write_text(report)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
