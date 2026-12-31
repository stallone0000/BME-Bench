from pathlib import Path
import json
import math
from statistics import mean
base=Path(__file__).resolve().parent
seed=json.loads((base/'seed_spec.json').read_text())
pooled=(.327,.156,.057,.0655,.234)
worst=(.648,.251,.098,.116,.328)
names=['Template','Phase','Clean path','Stray dye','Nucleotide']
oracle=['oracle-final1','oracle-final2','oracle-stress3a','oracle-stress3b']
def get(name):
    lines=(base/'results'/(name+'.log')).read_text().splitlines()
    reward=lines[-3]
    assert reward==('1.0' if name.startswith('oracle') else '0.0')
    secs=int(lines[-2].split('=')[1])/1000
    mem=int(lines[-1].split('=')[1])/2**30
    assert mem<=3
    scores=[list(map(float,l.split()[2:])) for l in lines if l.startswith('regime ')]
    return scores,secs,mem,reward
measurements=[get(s) for s in oracle]
dev,dupe,fresh,again=[r[0] for r in measurements]
assert dev==dupe and fresh==again and dev!=fresh and len(dev)==len(fresh)==12
assert all(t<120 for _,t,_,_ in measurements)
flags=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
controls=[get(s) for s in flags]
assert len(controls[-1][0])==len(controls[-2][0])==12
doc=[]
p=doc.append
p("""# Round 0 engineering report

## Scope and source execution

This task adapts the all-token inference objective to synthetic fluorescence quality control. The paper's training experiments are outside scope. The fixed core uses the original visibility branches, head layout and tensor repositioning from the pinned repository. See PROVENANCE.md for line numbers. Fixed positional attention is evaluated densely on ARM64 CPU. No weights, CUDA slot, external dataset or network access are needed.

The only submitted inputs to scoring are two inclusive directional streams. A separate process receives NumPy input arrays and returns bounded float32 tensors. The evaluator validates the original model prefix by SHA-256 and executes that prefix separately to compute the joint logits, so an alternate decoder in the submission cannot replace it. Audit probes repeatability, changes at the first, last and internal cycles, and separation of batched reads. These are empirical tests of the contract, not a formal proof of causality or a security sandbox. A separate alignment check in a-controls/alignment.py compares every position against a direct sum over eligible states at five lengths.

## Physical and statistical model

Each run supplies 384 independently labelled standards and 512 unknown synthetic molecules. Panel rows share an ancestral sequence. The physical base depends on template identity and phase, with a real base on each flank. Break flags are imperfect. A phase change alters panel indexing, a wrong incorporation changes only the fluorescent colour, and interfering dye superposes another spectrum across an entire tract. Burst dropouts remove measurements while the latent states evolve. All 12 regimes use these effects in combination.

| Index | Principal stress |
|---|---|
|0|Mixed errors and intermittent missing cycles|
|1|Closely related copies and frequent template changes|
|2|High phase turnover and high panel divergence|
|3|Short contamination tracts and weaker bleed|
|4|Extended dropout bursts|
|5|Frequent colour substitutions and strong contamination|
|6|Large read noise on a homologous panel|
|7|Dominant stray light|
|8|Both source and phase turnover on similar templates|
|9|Rapid mosaic changes and incorporation errors|
|10|Combined dropout, phase and contamination turnover|
|11|Joint noise, weak bleed and frequent changes|

The oracle learns flag-dependent turnover, destination frequencies and initial priors from standards. It fits a shared colour-confusion mixture with dye-specific spectra and a pooled detector variance. Two factorized scans propagate all 120 joint hypotheses. The left stream carries the prior except at the leading endpoint. The right stream carries likelihoods. Each stream compensates distance weighting using only its allowed history. The shared attention layer combines them at the withheld cycle and the evaluator marginalizes all hypotheses consistent with each truth event. The model trades clean false positives against dye misses, while an alternative template, a shifted cycle or optical corruption can explain the same apparent mismatch.

## Calibration and repeatability

Every entry is a loss in nats. Margin is 100 × (limit − loss) / limit. The mean gives each regime equal weight and the maximum enforces the per-regime ceiling. Streams use the same 12 instruments and independently generated panels, standards, hidden paths, substitutions, noise and missingness. The primary suite uses stream 0. Stream 1 was a calibration probe. Stream 2 exposed 14.54% margin at the original clean maximum of 0.095. Only that limit changed, to 0.098. The final independent check uses stream 3, reserved until after this change. The private fresh.py differs from tests/grade.py only in the stream index.

| Scope | Axis | Limit | Dev | Margin | Unseen | Margin |
|---|---|---:|---:|---:|---:|---:|""")
for label,fn,ceil in [('Mean',mean,pooled),('Maximum',max,worst)]:
    for name,col,col2,cap in zip(names,zip(*dev),zip(*fresh),ceil):
        x,y=fn(col),fn(col2)
        m,n=100*(1-x/cap),100*(1-y/cap)
        assert 15<=m<=24 and 15<=n<=24,(name,m,n)
        p(f'| {label} | {name} | {cap} | {x:.7f} | {m:.2f}% | {y:.7f} | {n:.2f}% |')
p("""
Both runs per suite had identical unrounded per-regime scores. Hard checks are pass/fail with no numerical headroom. All four passed schema, finite range, directional and batch isolation probes, prefix integrity and 12 of 12 regime locks.

| Run | Reward | Seconds | Peak GiB | 600 s / time |
|---|---:|---:|---:|---:|""")
for s,(_,t,mem,r) in zip(oracle,measurements):
    p(f'| {s} | {r} | {t:.3f} | {mem:.3f} | {600/t:.1f}× |')
p("""
Times include verifier startup and imports, measured around tests/test.sh. Peaks are container cgroup memory. The internal timeout is 560 s. Docker used the required dev tag, two CPUs, two threads per library, 3 GiB memory and swap ceiling, no networking and automatic removal. See results/ for raw logs.

## Mechanical controls

The bypass adds a working independent predictor while leaving the starter untouched. The static control combines separate spectral discriminants with exponentially discounted evidence for one local alignment. The strong baseline shares the oracle's full joint scans, fitted transition matrices, endpoint handling and attention compensation. It models each base and contamination class by a fitted full-covariance Gaussian with diagonal regularization and a broad robust tail. This is a substantial classical solver. Its error is most pronounced when a distinct wrong colour looks like persistent contamination.

| Control | Reward | Regimes exceeding any cap | Regimes exceeding ≥2 caps | Seconds | Peak GiB |
|---|---:|---:|---:|---:|---:|""")
for s,(rows,t,mem,r) in zip(flags,controls):
    bad=[[name for name,x,c in zip(names,row,worst) if x>c] for row in rows]
    count=sum(len(z)>=2 for z in bad)
    fail=str(sum(map(bool,bad))) if rows else 'encoder missing'
    p(f'| {s} | {r} | {fail} | {count if rows else "n/a"} | {t:.3f} | {mem:.3f} |')
assert count>=4
p("""
### Strong baseline losses

| Run | Template | Phase | Clean path | Stray dye | Nucleotide | Exceeded limits |
|---|---:|---:|---:|---:|---:|---|""")
for i,row in enumerate(rows+[list(map(mean,zip(*rows)))]):
    excess=[n for n,v,c in zip(names,row,pooled if i==12 else worst) if v>c]
    p('| '+('Mean' if i==12 else str(i))+' | '+' | '.join(f'{v:.7f}' for v in row)+' | '+(', '.join(excess) or 'none')+' |')
p("""
This establishes discrimination against these implementations. No frontier model trial was run. These synthetic results do not estimate clinical performance.""")
(base/'A-REPORT.md').write_text('\n'.join(doc)+'\n')
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['bidirectional masked global fusion and endpoint repositioning','phase-aware mosaic template inference','multichannel spectral calibration and contamination tracking'],wrong_controls_failed=4,strong_baseline_failed_regimes=count)
(base/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
