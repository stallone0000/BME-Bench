import json
from pathlib import Path
base=Path(__file__).resolve().parent
a=base.parent
seed=json.loads((a/'seed_spec.json').read_text())
controls=['nop','standalone_bypass','decoupled_or_static','replay','linear24','strong_competent_baseline','balanced128']
runs=['oracle_1','oracle_2',*controls,'repeat']
results={x:json.loads((base/x/'results.json').read_text()) for x in runs}
def rows(x):
    return results[x]['cases'][1:]
def tags(r):
    return ''.join(k for k,v,l in zip('LMDCX',r['penalties'],r['limits']) if v>l)
def exact(x):
    return [{k:v for k,v in r.items() if k!='seconds'} for r in results[x]['cases']]
assert exact('oracle_1')==exact('oracle_2')
assert exact('strong_competent_baseline')==exact('repeat')
strong=rows('strong_competent_baseline')
multi=sum(len(tags(r))>=2 for r in strong[:-1])
assert multi>=4
s="""# Role A repair verification

The original balanced control reproduced 14/14 and 1.0 on the inherited verifier (repair/balanced_original). Its limits had been set on a different suite. The repaired verifier preserves the twelve B ensembles and the original four feature definitions. It adds the matrix of early to late joint exposure covariances. Matching marginal means and within-period dispersion can still misrepresent which late exposures accompany an early lineage and marker pattern. All five statistics must survive at three nested cache sizes using actual histories without repeats. Every group ceiling uses its four-case maximum and every pooled ceiling uses the twelve-case mean, multiplied by 1.205 and rounded up to four decimals. There are no per-seed thresholds or oracle index tables.

## Execution and independence

The protected C++ driver builds dated binary trees and two grid population models per draw. The oracle extends the upstream nearest marked ancestor traversal with full-tree MRCA lookup, inherited missingness and ordered marker flips. The fixed generic event sweep integrates visible attachments against the revised inverse population. The serial coalescent sweep uses all edges for both log densities. Every draw is printed and checked independently before panel quality can earn credit. The independent Python reference uses descendant masks, reverse index propagation, knot-split analytic hazards and direct vector means. The panel optimizer uses centered Gram matrices, seeded annealing over exchanges and local polishing with a fourth-power objective. It uses the same scales across all ensembles. See PROVENANCE.md for the source mapping.

Rebuild with the environment Dockerfile and the designated dev tag. From this authoring directory run `bash repair/check.sh oracle_1` or substitute a control name (use balanced_original for replay). The wrapper uses fresh ARM64 containers with automatic removal, no network, two CPUs, no GPU and a 3 GiB memory limit. Per-run full precision JSON, reward, console output and cgroup peak bytes are in repair/. The smoke build passed. Historical B logs and pre-repair A logs describe earlier grading.

## Outcomes

The standalone Python implementation processes the smoke stream outside the linked engine. Static selection takes the top corrected weights after solving both biological operators. Replay is the unchanged previously passing code. The three updated greedy controls use independent tree labelling, the exact five features and revised G limits with best single exchanges. Linear24 sums normalized losses. The other two sum their squares with 24 or 128 starts. Repeat runs the 24-start version again.

| Run | Pass / 14 | Reward | Seconds | Peak MiB | Regimes over ≥2 axes | Pooled misses |
|---|---:|---:|---:|---:|---:|---|
"""
for x in runs:
    r=results[x]
    reward=float((base/x/'reward.txt').read_text())
    peak=int((base/x/'peak').read_text())/2**20
    assert peak<=3072 and r['counts']['total']==14
    assert reward==float(x.startswith('oracle')) and all('penalties' in z for z in rows(x))
    n=sum(len(tags(z))>=2 for z in rows(x)[:-1])
    s+=f"| {x} | {r['counts']['pass']} | {reward} | {r['seconds']:.3f} | {peak:.2f} | {n} | {tags(rows(x)[-1]) or 'none'} |\n"
slow=max(results[x]['seconds'] for x in runs[:2])
assert slow<120
s+=f"""
Both oracle runs agreed exactly on all errors, scores and outcomes. The slower verification leaves {600/slow:.2f}× timeout capacity. The updated 24-start control also repeated exactly and exceeded at least two axes in {multi} regimes. All its biological checks passed.

## Headroom

L, M, D, C and X denote lineage, marker, dispersion, change and cross-time covariance. Each entry gives the oracle penalty and 100 × (1 − penalty / ceiling). The last column lists the updated 24-start control's misses. Easier cases share their group ceiling, so individual margins can exceed the binding group margin.

| Regime | L | M | D | C | X | Control |
|---|---|---|---|---|---|---|
"""
o=rows('oracle_1')
for r,b in zip(o,strong):
    s+='| '+r['name']+' | '+' | '.join(f'{v:.7f} ({100*(1-v/l):.2f}%)' for v,l in zip(r['penalties'],r['limits']))+' | '+(tags(b) or 'none')+' |\n'
s+='\n| Binding scope | L | M | D | C | X |\n|---|---|---|---|---|---|\n'
for i,k in enumerate(['G=5','G=6','G=7','Pooled']):
    group=o[i:12:3] if i<3 else o[-1:]
    margins=[100*(1-max(r['penalties'][j] for r in group)/l) for j,l in enumerate(group[0]['limits'])]
    assert all(15<=m<=24 for m in margins)
    s+='| '+k+' | '+' | '.join(f'{m:.2f}%' for m in margins)+' |\n'
s+='\n| Numerical invariant | Worst | Limit | Margin |\n|---|---:|---:|---:|\n'
for j,(k,l) in enumerate(zip(['Log density ratio','Joint probability','Simplex sum','Range excursion'],[2e-8,2e-9,1e-10,1e-12])):
    v=max(r['errors'][j] for r in o[:-1])
    assert all(r['errors'][j]<=l for r in strong[:-1])
    s+=f'| {k} | {v:.9g} | {l} | {100*(1-v/l):.5f}% |\n'
s+='\nDiscrete checks are exact. Both builds passed protected-file hashes and compilation. All twelve cases passed finite row widths, exactly 4F unique in-range indices and no trailing output. No fractional credit or slack applies. The biological inputs are simulated neutral cell histories. This test covers posterior interpretation and compression, not full-chain inference or clinical validation.\n'
(a/'A-REPORT.md').write_text(s)
status=dict(status='ready_for_b',task_id=a.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['serial coalescent density correction','timed marker histories and missing subtree pruning','marked ancestry and joint marker prevalence probes','progressive posterior compression with cross-time covariance'],wrong_controls_failed=len(controls),strong_baseline_failed_regimes=multi)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
