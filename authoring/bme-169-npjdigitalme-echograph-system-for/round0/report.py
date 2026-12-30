"""Regenerate private evidence from completed container logs."""
from pathlib import Path
import re,json
import ast
from math import isclose
out=[]
emit=out.append
task=Path.cwd().name
t=Path('../../tasks')/task
src=(t/'tests/grade.py').read_text()
limits,caps=[ast.literal_eval(re.search(line+r'=np.array\((.*)\)',src)[1]) for line in ['LIMITS','CAPS']]
runs={}
for p in Path('results').glob('*-*.log'):
    x=p.read_text()
    rows=[list(map(float,l.split()[1:])) for l in x.splitlines() if re.match(r'^\d+ ',l)]
    mean=[float(v) for v in re.search(r'pooled (.+)',x)[1].split()] if rows else []
    dur=float(re.search(r'real\s+0m([\d.]+)s',x)[1])
    peak=int(re.search(r'(?m)^(\d{8,})$',x)[1])
    digest=re.search('output digest (.+)',x)[1] if mean else ''
    runs[p.stem]=(rows,mean,dur,peak,re.search(r'(?m)^([01][.]0)$',x)[1],digest)
emit("""# Round 0 engineering report

## Scope and execution

Theme 11, clinical NLP and decision support. The task evaluates synthetic paired echocardiography Findings at the pruned extraction stage. The upstream implementation contains a real span-pair scorer and prediction-to-graph conversion. It also has a reward dispatcher, but the paper's weighted comparison is missing from the pinned release. That gap is directly assessed. See PROVENANCE.md for the source map and preprint versus publication details.

The evaluator uses the fixed image copy of the two upstream PyTorch pair operations on mode-specific span tensors. It adds the two mention logits and takes the channel of the proposed relation. Those scores enter the exact target law and the decoder input. The tokenizer and get_entity assemble the actual linked annotations used for audit. A separate process imports the workspace RelationExtractor.decode and the extended compute_reward. A runnable solver in another directory leaves these calls unimplemented. The verifier independently reconstructs and grades every submitted graph and mass triple. Direct imports plus the trusted score and graph path enforce integration.

The implementation uses an offline CPU head instead of loading the transformer and its external assets. It measures downstream extraction and uncertainty preservation, with no claims about patient performance, learned language understanding or clinical safety. The fixed 16-graph review limit, mode uncertainty and association constraints are benchmark extensions. Synthetic paired snippets may come from different examinations. A single packet is an ordered review workload.

## Evaluation design

Each suite has 144 packets, 2,124 paired fields and 33,984 graph audits. Each packet covers 13–16 fields. Exact spans, directed relations, weighted incoming facts, adjacent match dependence and packet score distributions compete for the same 16 interpretations. Matched mass is within-field multiset overlap with weight ten on measurement-bearing facts. The distribution loss scales integrated absolute CDF error by finite-ensemble resolution plus a fixed floor. Every regime has all five ceilings, in addition to five pooled gates.

The 12 indexed regimes, in order, cover bilateral chamber measurements, numeric valve perturbations, left/right confusion, observation-heavy reporting, complete measurement replacement, valve attachment drift, directional reversal, phrase truncation, dense paired quantitative findings, sparse assertion cues, mixed corruption and persistent mode shifts. Each uses a different mix of content and evidence conditions. Reference and hypothesis grids align. Exact side, numeric and unit text, polarity and attachment determine credit. A missing optional mention is legal. Invented options, missing mandatory evidence and competing attachments on the same port fail outright.

The oracle computes local sufficient statistics, sums over latent mode sequences and propagates matched-mass distributions. Local moment balancing and exchange give an initial ensemble. Cross-replica swaps, conditional graph replacement and a final path optimization over cumulative mass trade local accuracy against joint and distribution errors. The verifier uses separate code for the probability calculations and an independent fact extractor. Private a-controls/check.py also directly sums every graph and mode pair on six reduced packets, checks rejection of perturbed audit counts, and scans both suites' candidate dimensions and logits. See results/check.log.

## Reproducibility

Built the environment with the authorized development tag and ran the entry points through verify.sh with docker run --rm, no network, two CPUs, 3 GiB memory and no swap allowance beyond that limit. Only the CPU path is used. No compose override or GPU slot is needed. The one public smoke passed with the oracle. Seed 938717 was used for development. A new random seed was drawn after threshold selection and stored in holdout.seed. Only the seed differs for the fresh suite. The checks below include a final strict type check and restrict the CDF sum to its exact stated support. Each digest covers the complete serialized graphs and audit outputs.

|Suite|Seed|Run seconds, including interpreter|Peak cgroup bytes|Reward both|Output SHA-256, identical on both|
|---|---|---|---|---|---|""")
for name,seed in [('dev',938717),('fresh',int(Path('holdout.seed').read_text()))]:
    x,y=[runs[f'{name}-{i}'] for i in [1,2]]
    assert x[:2]==y[:2] and x[4]==y[4]=='1.0' and x[5]==y[5] and len(x[0])==12
    emit(f'|{name}|{seed}|{x[2]}, {y[2]}|{max(x[3],y[3])}|1.0|{x[5]}|')
slow=max(v[2] for k,v in runs.items() if v[4]=='1.0')
assert slow<=120 and all(v[3]<3*2**30 for v in runs.values())
emit(f'\nSlowest reference took {slow:.3f} s. The 600 s verifier allowance is {600/slow:.1f}× that duration and the internal 560 s guard is {560/slow:.1f}×. GPU allocation and VRAM usage are zero.')
emit("""
## Headroom

Headroom is 100 × (limit − loss) / limit. The individual regime column is evaluated at the largest of the 12 means for that metric. All errors are lower-is-better. Legality, cardinality and exact mass checks allow zero violations and had zero violations on both repetitions of both suites.

|Gate|Axis|Ceiling|Dev|Dev margin|Fresh|Fresh margin|
|---|---|---:|---:|---:|---:|---:|""")
for mode,ls in [('Pooled',limits),('Worst regime',caps)]:
    for i,(metric,limit) in enumerate(zip(['Span','Edge','Fact','Adjacent','Packet'],ls)):
        line=f'|{mode}|{metric}|{limit}|'
        for name in ['dev-1','fresh-1']:
            rows,mean=runs[name][:2]
            val=mean[i] if mode=='Pooled' else max(x[i] for x in rows)
            margin=100*(1-val/limit)
            assert 15<=margin<=24
            line+=f'{val:.10f}|{margin:.2f}%|'
        emit(line)
emit("""
## Mechanical controls

Each control is installed from a-controls into a new container. The static and strong versions reuse the oracle's correct upstream integration and exact audit implementation. The strong comparator shares exact local statistics and full posterior inference, including the score distribution. It balances the complete local feature space with greedy construction and coordinate exchange. Five initializations, quantile targets, linear assignment and exact transposition improvements jointly optimize the ordering for adjacent and total-score accuracy. Its main limitation is that it fixes the per-field ensemble before optimizing across fields. It is competitive on all three local axes.

|Control|Reward|Span|Edge|Fact|Adjacent|Packet|Regimes failed|Cause|
|---|---:|---:|---:|---:|---:|---:|---:|---|""")
for name,why in [('nop','Untouched decoder raises'),('standalone_bypass','Working package installed separately, active decoder still raises'),('decoupled_or_static','Repeated independent maximum-marginal local graph'),('strong_competent_baseline','Both adjacent and packet limits')]:
    rows,mean,_,_,reward,_=runs[name+'-1']
    assert reward=='0.0'
    cols='|'.join(f'{v:.10f}' for v in mean) if mean else '—|—|—|—|—'
    fails=sum(any(v>l for v,l in zip(row,caps)) for row in rows)
    emit(f'|{name}|{reward}|{cols}|{fails if rows else "API failure"}|{why}|')
both=[i for i,row in enumerate(rows) if row[3]>caps[3] and row[4]>caps[4]]
assert len(both)>=4 and mean[3]>limits[3] and mean[4]>limits[4]
emit(f'\nThe strong control breached both ceilings in {len(both)} regimes ({", ".join(map(str,both))}, zero-based). It passed local gates. Full per-regime vectors and timings are in results/. These trials establish the mechanical gate. A blind frontier-model trial remains a separate evaluation.')
Path('A-REPORT.md').write_text('\n'.join(out)+'\n')
seed=json.load(open('seed_spec.json'))
s=dict(status='ready_for_b',task_id=task,subdomain='T11_BHI',stack='neuro-signal',gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['span-pair tensor and mention scoring','constrained sentence-level clinical entity and relation extraction','measurement-weighted incoming fact comparison','correlated packet score uncertainty preservation'],wrong_controls_failed=4,strong_baseline_failed_regimes=len(both))
Path('A-STATUS.json').write_text(json.dumps(s,indent=2)+'\n')
