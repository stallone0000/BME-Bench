from pathlib import Path
import json,re
root=Path(__file__).resolve().parent
results=root/'results'
def read(name):
    lines=(results/(name+'.log')).read_text().splitlines()
    return lines
def values(lines,key):
    return [float(x) for x in next(s for s in lines if s.startswith(key+' ')).split()[1:]]
def summary(lines):
    return sum([values(lines,key) for key in ('mean','max','peak')],[])
def cases(lines):
    return [[float(f) for f in s.split()] for s in lines if re.match(r'^\d+ ',s)]
def reward(lines):
    return lines[-2]
def measured(lines):
    return float(next(s for s in lines if s.startswith('real')).split('m')[1][:-1])
def seed(key):
    return (root/(key+'_seed')).read_text().strip()
labels=['Fast','Intermediate','Slow','Moved','Handoff']
bound=[.0334,.0333,.0352,.01105,.00756,.0355,.036,.038,.015,.00988,1.30]
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
for c in controls:
    assert reward(read(c))=='0.0'
runs=['dev','holdback','recheck','final']
logs=[[read(name+str(i)) for i in (1,2)] for name in runs]
for one,two in logs:
    assert one[:17]==two[:17] and len(cases(one))==12
    assert reward(one)==reward(two)=='1.0'
peak=max(int(l[-1]) for pair in logs for l in pair)
worst=max(measured(l) for pair in logs for l in pair)
assert peak<=3*1024**3 and worst<=120
strong=read(controls[-1])
record=cases(strong)
fails=[[i for i in range(6) if row[4+i]>bound[i+5]] for row in record]
both=sum(len(x)>=2 for x in fails)
total=sum(bool(x) for x in fails)
assert both>=4 and sum(a>b for a,b in zip(values(strong,'mean'),bound))>=2
report=f"""# Role A execution report

## Scope and grounding

This CPU task tests low-bit storage of the activation stream for replay of a recurrent protein encoder. See PROVENANCE.md for the pinned sources. The input contains synthetic, unaligned homolog families. The paper's ordered context, relocated patches and restored position indices determine the actual activation stream. The original tokenizer, concatenation, segment split and token/position embedding code run on every family. The cleaned modules rename the batch classes to SegmentBatch and SpanBatch and the embedding module to PositionBlock. Both pack and compress must be implemented in place. A separate process checks use of all five required calls. The judge hashes immutable source, independently reconstructs every coordinate, decodes bytes and recomputes the state deviations from the frozen front end.

The extension uses seeded calibration projections and a small diagonal selective scan in place of external fused blocks. It measures numerical replay only. There are no pretrained model predictions, fitness claims, or patient-facing safety claims. The benchmark's safety conditions concern storage legality, coordinate fidelity and bounded state deviation.

## Challenge and oracle

Every lane has a signed four-bit base and only four optional half-steps per 32 real or padded samples. Storage is exactly 19 bytes per lane per tile. An error can survive across tiles and chains. Optimizing one retention horizon can hurt the others. The readout samples the state immediately before a moved residue, whereas the handoff samples all components after the last serialized token. Context boundaries and mask boundaries need different treatment.

The oracle compiles a C++17 kernel and installs two Python methods in the vendored modules. It searches all three local rounding choices in a beam stratified by refinements spent. It prices propagated component errors, projected errors and row ends together. A discounted residual cost and deduplication of nearby state triples preserve alternatives until traceback. Refinement counters reset at tile edges, numerical states do not. A second pass reweights high normalized errors and can replace complete lane trajectories when this reduces the worst relative cost. No state is spliced across time. The independent decoder never imports the oracle.

## Final Docker runs

Harbor 0.28.0 loaded task.toml with two CPUs, zero GPUs and the in-container verifier. The actual checks used build.sh and run.sh with the authorized image tag, no network, two threads, automatic container removal and a 3 GiB memory limit. No weights, installs or GPU allocation. Logs in results/ include elapsed verifier times and cgroup memory. The largest measured oracle peak was {peak} bytes ({peak/2**20:.2f} MiB), the longest verification {worst:.3f} s, giving {600/worst:.1f}× timeout headroom. This is Docker verification and local Harbor schema loading. No frontier agent trial was run.

| Suite | Seed | Rewards | Verify seconds | Input + archive SHA-256 |
|---|---:|---|---|---|
"""
for label,key,(a,b) in zip(['Dev','Fresh','Recheck','Extra'],['7819763',seed('holdback'),seed('recheck'),seed('final')],logs):
    report+=f'| {label} | {key} | 1.0, 1.0 | {measured(a)}, {measured(b)} | {a[0].split()[1]} |\n'
report+="""
The digest covers the complete returned binary stream including lengths, IDs and positions. Repeated results match bit for bit. The fresh suite holds the regime definitions fixed and changes the seed for every sequence, span schedule and projection. Two earlier stress draws also passed twice. During calibration, one draw had only 12.6% margin on the handoff cap. The final family ceilings for slow, moved and handoff were adjusted before the last three stress draws. Pooled limits stayed fixed. A further trial passed but had an 8.36% handoff margin. I added trajectory reweighting and reran that draw (recheck) as well as the dev suite and another independent seed (final). To keep the additional trajectories within the desired excursion margin I penalized large component deviations and balanced the intermediate component more tightly. The last holdback seed was drawn after all algorithm and ceiling changes. Earlier logs are in results/first/, results/second/ and results/third/.

## Numerical margins

Each percentage is 100 × (ceiling − observed) / ceiling. A family row uses the worst of the 12 values independently per metric. Comparisons use full precision.

| Check | Ceiling | Dev | Margin | Fresh | Margin |
|---|---:|---:|---:|---:|---:|
"""
margins=[]
for name,cap,x,y in zip(['Mean '+s for s in labels]+['Family '+s for s in labels]+['Absolute peak'],bound,summary(logs[0][0]),summary(logs[1][0])):
    u,v=[100*(1-a/cap) for a in (x,y)]
    margins.extend((u,v))
    report+=f'| {name} | {cap} | {x:.8f} | {u:.2f}% | {y:.8f} | {v:.2f}% |\n'
report+="""
| Supplemental check | Recheck | Margin | Extra | Margin |
|---|---:|---:|---:|---:|
"""
for name,cap,x,y in zip(['Mean '+s for s in labels]+['Family '+s for s in labels]+['Absolute peak'],bound,summary(logs[2][0]),summary(logs[3][0])):
    u,v=[100*(1-a/cap) for a in (x,y)]
    margins.extend((u,v))
    report+=f'| {name} | {x:.8f} | {u:.2f}% | {y:.8f} | {v:.2f}% |\n'
report+="""
| Exact invariant | Dev | Fresh |
|---|---|---|
| Required call sites, frozen prefixes and array schema | 12/12 | 12/12 |
| IDs and original positions | 12/12 | 12/12 |
| Byte count, reserved bits, signed nibbles, ordered exceptions and zero padding | 12/12 | 12/12 |
| All samples bracketed, no more than four refinements per tile and lane | 12/12 | 12/12 |

These discrete conditions have zero permitted violations. The extra private boundary check covers touching and full spans, ambiguous symbols, terminal gaps, one-residue chains, tile edges and malformed headers or tails.

## Negative controls

| Control | Integration | Reward | Cause |
|---|---|---:|---|
| nop | fail | 0.0 | Untouched pack entry point |
| standalone_bypass | fail | 0.0 | Independent serializer and a separate complete compressor pass their own interface smoke. The actual package remains untouched. |
| decoupled_or_static | pass | 0.0 | Per-tile pointwise squared-error minimizer violates all five means and the peak bound |
| strong_competent_baseline | pass | 0.0 | Both readout and handoff means exceed the limits |

The strongest control shares the archive encoder, calibrated signal, event weights and initial quadratic objective with the oracle. It uses exhaustive five-sample receding horizons with terminal state value, adaptive slot prices, three price restarts, then up to six refinement sweeps. Single and paired edits within a tile use the exact quadratic effect on the entire remaining stream, including later tiles, with a backward cost matrix and adjoint. It keeps the best trajectory per lane. It passes the exact and peak requirements.

| Control | Fast | Intermediate | Slow | Moved | Handoff | Peak |
|---|---:|---:|---:|---:|---:|---:|
"""
for c in controls[-2:]:
    l=read(c)
    report+='| '+c+' | '+' | '.join(f'{v:.9f}' for v in values(l,'mean')+values(l,'peak'))+' |\n'
report+=f"""
The strong control fails at least one family ceiling in {total} of 12 regimes. In {both} it fails **both** moved and handoff. All other family errors are below their caps. The following rows use the verifier's zero-based IDs.

| ID | Family variation | Tokens | Moved | Handoff | Failed |
|---:|---|---:|---:|---:|---|
"""
descriptions=['short conserved chains','four divergent clades','multi-span two-clade families','single long patches','high deletion and insertion rates','long periodic chains','short variable fragments','insertion-rich low drift','high divergence with unknowns','tandem repeats','alternating composition bias','long heterogeneous clades']
for desc,row,failed in zip(descriptions,record,fails):
    report+=f"| {int(row[0])} | {desc} | {int(row[1])} | {row[7]:.9f} | {row[8]:.9f} | {', '.join(labels[j] for j in failed) or 'none'} |\n"
report+="""
## Audit trail

Build with bash build.sh from the private authoring directory. Run bash run.sh oracle or supply a control name without its extension. The optional second argument is the absolute path to the verifier directory for a different seed. The fresh directory is holdback/. Scripts enforce two CPUs, all four two-thread environment settings and automatic removal. The public manifest is in PUBLIC-HANDOFF.md. results/manifest.sha256 also covers solution and tests. No development-only assets are copied into the public workspace.
"""
(root/'A-REPORT.md').write_text(report)
print("All margins", min(margins), max(margins))
assert min(margins)>=15 and max(margins)<=24
data=json.loads((root/'seed_spec.json').read_text())
status=dict(status='ready_for_b',task_id=data['task_id'],subdomain=data['subdomain'],stack=data['stack'],gpu_required=False,repo_url=data['repo_url'],commit_sha=data['head_sha'],real_system_mechanisms=['Unaligned homolog context packing with restored residue coordinates','Token and sequence-local position embedding concatenation','Low-bit activation archive with input-selective recurrent replay and causal readouts'],wrong_controls_failed=4,strong_baseline_failed_regimes=total,strong_baseline_two_axis_failed_regimes=both)
(root/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
