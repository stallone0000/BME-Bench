from verify_r1 import *
check()
controls=['r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
oracles=['dev1','dev2','fresh1','fresh2']
report=(log/'introduction.md').read_text()
report+='''| Run | Reward | Checks passed | Regimes failing | Pooled displacement | Target | Log volume | Transport | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
'''
for name in controls+oracles:
    d=read(name)
    n=sum(k.startswith('regime_') and bool(v['fail']) for k,v in d['families'].items())
    vals=' | '.join(f"{v['mean']:.6f}" for k,v in metrics(d).items() if k.startswith('pooled_'))
    report+=f"| {name} | {d['reward']} | {d['counts']['pass']}/200 | {n}/4 | {vals} | {d['elapsed_sec']:.2f} |\n"
for name in controls[:2]:
    d=read(name)
    assert d['families']['integrity_and_antibypass']['fail']==0
    assert d['families']['planning_geometry_unit_edge_cases']['fail']==0
    assert d['families']['causality_determinism_statelessness']['fail']==0
    assert sum(v['fail'] for k,v in d['families'].items() if k.startswith('regime_'))==16
prior = list(metrics(read('r0_winner')).values())[:3]
if all(v["mean"]>limit for v,limit in zip(prior,[.174,.175,.0189])):
    report+='\nEven with the previous pooled displacement, target and log-volume limits of 0.174 mm, 0.175 mm and 0.0189, the winner fails all three unchanged measurements on the new inputs. The transport metric changed, so it is excluded from that comparison.\n'
report+='''
Both the archived winner and the low-order control passed the file and hook checks, planning edge cases, replay and leakage checks. They each returned all 160 pairs and failed all 16 per-regime ceilings. This isolates a numerical failure under the new acquisition model. The standalone and untouched controls have identical graded behavior because verification imports only the original entry point.

## Accuracy locks

All four errors are pairwise measurements averaged within each group and across the cohort. Every pooled cap is below the mean of the four corresponding local caps. Each local lock can reject a candidate that succeeds on average. The following percentages use 100 × (1 − measured / ceiling). Hard physical, conservation, integrity and resource checks apply separately.

| Scope and error | Ceiling | Dev | Margin | Fresh | Margin |
|---|---:|---:|---:|---:|---:|
'''
d1,d2=read('dev1'),read('fresh1')
for k,v in metrics(d1).items():
    w=metrics(d2)[k]
    report+=f"| {k} | {v['limit']} | {v['mean']:.7f} | {v['headroom_pct']:.2f}% | {w['mean']:.7f} | {w['headroom_pct']:.2f}% |\n"
report+='''
## Hard exclusions and reproducibility

| Per-pair safeguard | Limit | Dev extreme | Fresh extreme |
|---|---:|---:|---:|
'''
for key,limit in [('min_j','≥ 0.45'),('max_j','≤ 2.25'),('max_abs_disp_mm','≤ 25'),('round_trip_mm','≤ 0.045'),('cov_max_diff','≤ 0.045')]:
    op=min if key=='min_j' else max
    v,w=(op(r[key] for r in rows(d)) for d in (d1,d2))
    report+=f'| {key} | {limit} | {v} | {w} |\n'
peak=max(c['metrics']['peak_rss_mib'] for s in oracles for c in read(s)['cases'] if c['name']=='peak_memory_le_3gib')
worst=max(read(s)['elapsed_sec'] for s in oracles)
a=headroom(d1)+headroom(d2)
report+=f'''
The four Docker oracle executions reached at most {peak:.2f} MiB process RSS and {worst:.3f} seconds of verifier time, giving {600/worst:.2f}× runtime headroom. Across both suites the 20 continuous ceilings had margins from {min(a):.2f}% to {max(a):.2f}%. Every repeated non-resource result was identical within each suite. This is evidence for the frozen seeds and the tested ARM64 host. Timings vary with host load.

The dev seed is 7319462. Calibration also used 20439081. The independent validation master seed 912873641 was run after freezing the reference and ceilings. The private copy r1/fresh.py differs from the installed grader only at that seed. The three sets of 160 patient seeds are disjoint. All fields, anatomy, treatment labels and acquisition errors are generated anew. No validation results were used to set limits. The 160 dev and 160 validation truth maps also passed the independent cell orientation and geometry audit in r1/truth.log. The hard per-pair exclusions retain at least 15% headroom for the oracle on each suite, measured as 1 − observed / upper bound or 1 − lower bound / observed for the determinant floor. A small private regression demonstrates one reversed cell missed by the centred determinant, edge clamping, deposition collisions and eight-way splitting.

## Reproduction

Use bash r1/rebuild.sh from this private directory to rebuild the tagged image. Use bash run.sh oracle dev1 and bash run.sh oracle fresh1 fresh, then repeat with dev2 and fresh2. Each control uses bash run.sh NAME NAME. The archived replay is bash run.sh r0_winner original r0. Each named r1 subdirectory contains results.json, reward.txt and output.log. Calibration logs are exploratory and do not substitute for these runs. Use bash r1/truth.sh and python3 -B verify_r1.py for the independent audits. All containers use --rm, two CPUs, the four requested thread caps, no network, and a 3 GiB memory limit. The temporary tag is bmebench-a-{root.name}:r1. Remove it after verification.

The task uses the retained Apache licence. The public checks cover one small identity input, shapes and finiteness. The full task anonymity scan and syntax checks are recorded in r1/audit.log. The round-zero B and C reports are historical. Independent Round 1 review remains with Role B.
'''
(root/'A-REPORT.md').write_text(report)
status=json.loads((root/'round0/A-STATUS.json').read_text())
status.update(status='ready_for_b',round=1,wrong_controls_failed=5,strong_baseline_failed_regimes=4,
    real_system_mechanisms=['Interleaved cross-plane MRI motion, gain and opposite phase distortion','Bidirectional anatomical registration, Jacobians and cell orientation','Baseline plan commitment and physical equal-volume targets','Subvoxel occupancy and conserved follow-up volume'],
    controls={s:read(s)['reward'] for s in controls},oracle_rewards={s:read(s)['reward'] for s in oracles},
    continuous_margin_pct=[round(min(a),3),round(max(a),3)],runtime_headroom=round(600/worst,3),
    dev_pairs=160,fresh_pairs=160,archived_replay=1.0)
(root/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
