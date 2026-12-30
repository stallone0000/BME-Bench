from pathlib import Path
import json
base=Path(__file__).resolve().parent
def read(k):
    folder=base/k
    if k not in ['oracle','nop']: folder/='logs'
    return json.loads((folder/'results.json').read_text()),(folder/'reward.txt').read_text().strip()
def scored(k):
    return [c for c in read(k)[0]['cases'] if 'scores' in c]
assert scored('oracle')==scored('repeat')
strong='strong-competent-baseline'
report="""# Independent registration verification

**Needs Role A repair.** The reference implementation fails nine of sixteen pairs in six regimes and four of five means. All nine failures exceed the cycle limit. The strong baseline passes every mean and fails three pairs. Preserve the frozen cases during repair. Investigate inverse consistency and correspondence under oblique and breathing motion first.

## Public review and freeze

The eleven public hashes match the handoff. No identity, source URL, private path or host leaks were found. The authorized imaging GPU arm64 base retains root. The public measurement definitions specify ranks, masking, derivatives, directional pooling and threshold inclusivity. I found no scoring ambiguity. I preserved the preceding review under prior-B-y6gRj6 and froze the new tests in b-controls/frozen.sha256 before opening the solution or prior grading logic. Post-freeze comparison with the pinned upstream source confirmed the CUDA neighborhood operation, multi-head expectation, pullback and velocity integration path.

## Hidden workload

Fixed seeds drive compartment geometry, texture, motion and acquisition noise. A is the material lattice. B samples the inverse smooth map with cubic intensity interpolation and nearest labels. The generator checks inverse residual below 1e-7 voxel. Translation, linear deformation and quadratic cross terms act together. Two pairs each cover oblique MR, breathing CT, MR gain bias, CT streaks, noisy MR and CT gamma response. Single pairs cover thick slices, a smaller crop, stronger nonlinear MR motion and near-stationary CT. Pitches include 0.8 and 2.2 mm. Each pair contributes 1/16 to each mean and has mandatory individual bounds.

The scorer pools directions on truth-defined tissue and internal six-neighbor masks. It uses float64 determinants including one-sided boundary derivatives, linear interface quantiles, border-replicated cycle sampling and equally weighted axial bending means. Direct scoring of all target fields passed every bound with minimum determinant above 0.917 and worst cycle below 0.000282 mm. Opposite constant translations gave zero error and an injected boundary fold gave determinant −1.

The main container uses fresh temporary inputs with only images and pitches passed to isolated Python. The grader checks four runtime hashes, native launches, tensor contracts, read-only versions, and zero-mode replay at each level. Malformed outputs, crashes and timeouts fail closed. Invalid input volumes fall outside the public contract. The worker has 510 seconds within 575 seconds of grading. Shared root access limits protection against deliberate runtime tampering.

## Native Harbor 0.28.0

| Agent | Reward | Exceptions | Verification seconds |
|---|---:|---:|---:|
| Oracle | 0.0 | 0 | 8.431145 |
| Nop | 0.0 | 0 | 2.896475 |

The 600 second timeout gives 71.2 times oracle duration. Oracle made 208 native launches, reserved 916455424 CUDA bytes and used 2445246464 combined bytes, leaving 57.3% GPU and 24.1% combined margin. A fresh offline Docker replay reproduced every oracle score and minimum determinant exactly.

## Discrimination

| Submission | Passed | Failed | Failed acquisition regimes | Reward |
|---|---:|---:|---:|---:|
"""
for k in ['oracle','repeat','nop','standalone-bypass','naive',strong,'archived-winner','archived-lk']:
    d,r=read(k)
    count=d['counts']
    regimes={c['family'] for c in d['cases'] if 'index' in c and not c['passed']}
    report+=f"| {k} | {count['pass']} | {count['fail']} | {len(regimes) if scored(k) else 'unreached'} | {r} |\n"
report+="""
Full runs count runtime integrity, inference and resources, 16 pairs, aggregate means and time. Early exits count only executed checks. Nop raised the starter exception. The standalone FFT translation replacement failed decoder integrity. Naive independently averages smoothed local modes. The new strong control combines normalized patch heads, robust symmetric polynomial Lucas–Kanade, gain compensation, quadratic intensity adjustment and cycle correction. It fails bias pairs 2 and 12 and gamma pair 15. The archived strong-refined and classical-lk winners both fail. Run controls with bash b-controls/run.sh from the authoring directory. Harbor outputs are copied into b-controls/oracle and b-controls/nop.

## Quantitative comparison

Margin is 100 × (limit − oracle) / limit. Negative values exceed the cap. Required margin is 15%.

| Axis | Reduction | Oracle | Strong | Limit | Oracle margin |
|---|---|---:|---:|---:|---:|
"""
def value(k,key,red):
    rows=scored(k)
    return rows[-1]['scores'][key] if red=='mean' else max(c['scores'][key] for c in rows[:-1])
defects=[]
for key,limits in zip(['rms','interface','volume','cycle','bending'],[(.108,.167),(.158,.251),(.0083,.0154),(.000405,.00048),(.00224,.00470)]):
    for red,lim in zip(['mean','max'],limits):
        a,b=[value(k,key,red) for k in ['oracle',strong]]
        margin=100*(1-a/lim)
        report+=f'| {key} | {red} | {a:.12g} | {b:.12g} | {lim} | {margin:.2f}% |\n'
        if margin<15:
            defects.append(f'{key} {red} oracle {a} vs limit {lim}, margin {margin:.2f}%')
report+='\n## Failed oracle pairs by zero-based index\n\n'
for c in scored('oracle')[:-1]:
    if not c['passed']:
        report+=f"- {c['index']} {c['family']} exceeded "+', '.join(f"{k} {c['scores'][k]:.10g}" for k in c['failed'])+'\n'
(base.parent/'B-REPORT.md').write_text(report)
(base.parent/'B-STATUS.json').write_text(json.dumps(dict(status='needs_a_repair',defects=['Harbor oracle reward 0.0, reproduced offline. Nine pairs and four means fail.']+defects),indent=2)+'\n')
