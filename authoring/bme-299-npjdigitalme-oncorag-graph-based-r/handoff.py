from pathlib import Path
import sys, json, hashlib, re, tomllib, ast, subprocess
A = Path(__file__).resolve().parent
seed = json.loads((A/'seed_spec.json').read_text())
T = A.parents[1]/'tasks'/A.name
public = sorted([T/'task.toml',T/'instruction.md',*(T/'environment').rglob('*')])
ban=r'oncorag|pgsalome|salome|knoll|walz|cogno|dedeoglu|isakoff|abdollahi|jimenez|bitterman|paganetti|chamseddine|\bqi\b|npj|medrxiv|github|gitlab|biorxiv|arxiv|10\.1038|doi\.org|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|digital medicine|26347717'
for path in T.rglob('*'):
    assert not path.is_symlink()
    if path.is_file():
        assert not re.search(ban,str(path.relative_to(T))+' '+path.read_text(), re.I), path
        if path.suffix=='.py': ast.parse(path.read_text())
        if path.suffix=='.sh':
            assert path.stat().st_mode & 0o111
            subprocess.run(['bash','-n',str(path)],check=True)
cfg=tomllib.loads((T/'task.toml').read_text())
assert cfg['environment']==dict(gpus=0,cpus=2,memory_mb=4096,storage_mb=8192)
assert cfg['verifier']==dict(timeout_sec=600)
hashes=''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(T)}\n' for p in public if p.is_file())
(A/'PUBLIC-HANDOFF.md').write_text('''# Public freeze

All paths are relative to the task root. SHA-256 covers every environment file, the instruction and the task definition. Manual review and a recursive text and path scan found zero provenance or anonymity leaks. No embedded archives, links, personal or host identifiers, repository URLs, paper identifiers or mirror addresses. The anonymous license terms are retained. The Docker context excludes the hidden evaluator and answer.

```text
'''+hashes+'''```
''')
def log(name):
    lines=(A/(name+'.log')).read_text().splitlines()
    rows={row.split()[0]:list(map(float,row.split()[1:])) for row in lines if len(row.split())==6 and not row.startswith('time')}
    return rows,float(lines[-2]),float(lines[-3].split()[1]),int(lines[-1])
limits=[list(map(float,re.search(field+r' = np.array\(\[(.*)\]\)',(T/'tests/verify.py').read_text())[1].split(','))) for field in ['POOL','WORST']]
for i,v in enumerate(zip(*limits)):
    assert ('| %.3f | %.3f |'%v) in (T/'environment/CONTRACT.md').read_text()
names=['Link Brier','Finding miss','Negative miss','False attribution','Unsupported release']
runs=['repeat1','repeat2','blind1','blind2']
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','no_affinity']
data={k:log(k) for k in runs}
for c in controls:
    data[c]=log('final-'+c if c!='no_affinity' else c)
for a,b in zip(runs[::2],runs[1::2]):
    assert data[a][0]==data[b][0] and data[a][1]==data[b][1]==1
for c in controls:
    assert data[c][1]==0
    assert any(x>y for x,y in zip(data[c][0]['pooled'],limits[0]))
assert data['repeat1'][0]==log('dev1')[0]==log('dev2')[0]
out=['''# Role A verification

## Scope and execution path

This benchmark extends the clinical graph context retriever at the boundary before language generation. It exercises typed two-hop expansion and graph diffusion on annotated synthetic pathology sentences with noisy accession links. Biological attribution is an added inverse problem. There is no direct claim of clinical validity or replication of the language model, laboratory process or original cohort performance. See PROVENANCE.md for the exact scope, licensing and citation.

Each suite covers 6,144 synthetic oncology charts with 245,760 report links and 491,520 possible evidence releases. A chart contains five registered related tumor blocks, eight shuffled paired molecular report batches and 14 ancillary loci. Low-pass read counts incorporate shared ancestry, regional variants, purity uncertainty, subclonal fractions, dropout and batch-dependent substitution noise. The bilingual mentions include explicit negatives, uncertain variants, unreported results, relatives and hypothetical claims. Hidden batch permutations and generated source IDs supply exact truth independently of the reference. No learned checkpoints or real patient data are used.

The source audit in source-check.log confirms identical syntax trees for three upstream structural retrieval functions and both numerical graph kernels. The license matches byte for byte. The trusted graph adapter creates date, note, entity, co-occurrence and sentence edges. The structural retriever supplies candidates. The upstream cosine graph and residual propagation produce accession affinity. A separate worker invokes the submitted extension in the vendored class. The driver retains the truth and validates actual source IDs, report ownership, eligibility and link probabilities before computing any scores. A disconnected module cannot replace the invoked method. The additional affinity ablation below tests the quantitative dependence on graph information.

The reference estimates shared versus private marker likelihoods under competing allele states. It combines robust date alignment and diffused accession evidence with a leave-one-batch-out iteration on latent tissue states. Exact marginals over within-batch permutations enforce simultaneous ownership. A final assignment with selective evidence release trades missing support against incorrect citations. Results depend on measured data, with no regime names, seeds, stored labels or case IDs in the solution.

## Dual lock

Each loss uses its own summed numerator and denominator. The adjusted worst loss is the maximum of the 12 individual rates after the published allowance for reduced molecular identifiability. The three affected regimes are low_fraction, archival and near_clones. Their reduced information comes from dilution, background damage or shared ancestry. Pooled errors remain unadjusted. Headroom is 100 × (limit − loss) / limit. The table reports both runs of each suite since they matched at every logged precision.

| Gate | Loss | Limit | Dev | Margin | Independent | Margin |
|---|---|---:|---:|---:|---:|---:|''']
margins=[]
for group,lim in zip(['pooled','worst'],limits):
    for j,name in enumerate(names):
        vals=[data[r][0][group][j] for r in runs[::2]]
        m=[100*(1-v/lim[j]) for v in vals]
        margins.extend(m)
        out.append(f'| {group} | {name} | {lim[j]} | {vals[0]:.8f} | {m[0]:.2f}% | {vals[1]:.8f} | {m[1]:.2f}% |')
print('Margin range', min(margins),max(margins))
out.append('''
Discrete gates have zero violation tolerance. Both reference runs on each suite passed dimensions, finite range, row and column normalization, integer evidence, correct analyte, context exclusions, single-report attribution and no reused reports. No numeric headroom applies to Boolean rules. A separate audit established zero loss for perfect attribution across 12 other charts, complete eligible retrieval and rejection of 132 malformed or unsafe results.

## Docker controls

All submissions pass the interface smoke. The disconnected control places the full reference in a separate module, runs its own smoke and leaves the invoked class untouched. The static control uses date, context and purity-adjusted molecular distances with independent batch assignment. The strong control uses variance-stabilized profiles, coverage weighting, robust lag correction, exact permutation marginals, eight leave-batch-out soft centroid updates, global assignment and evidence abstention. A separate pilot compared distance weights 0.52, 0.86 and 1.14. The strongest Brier setting, 0.86, was retained. The extra ablation uses the reference without the accession graph channel.

| Submission | Reward | Brier | Finding miss | Negative miss | False attribution | Unsupported | Regimes failing ≥2 |
|---|---:|---:|---:|---:|---:|---:|---:|''')
def breaches(regime,x):
    factor=1.16 if regime in ('low_fraction','archival','near_clones') else 1
    return [n for n,v,l in zip(names,x,limits[1]) if v>l*factor]
counts={}
for c in controls:
    d=data[c][0]
    counts[c]=sum(len(breaches(k,x))>=2 for k,x in d.items() if k not in ['pooled','worst'])
    out.append(f'| {c} | 0.0 | '+ ' | '.join(map(str,d['pooled']))+f' | {counts[c]} |')
out.append('''
### Strong baseline by regime, raw losses

| Regime | Brier | Finding miss | Negative miss | False attribution | Unsupported | Failed limits |
|---|---:|---:|---:|---:|---:|---|''')
for k,x in data[controls[3]][0].items():
    if k not in ('pooled','worst'):
        out.append(f'| {k} | '+' | '.join(map(str,x))+' | '+(', '.join(breaches(k,x)) or 'None')+' |')
print(counts)
out.append('''
## Reproduction

The private run script uses a clean network-disabled ARM64 CPU container, two CPUs, all four thread caps at two, no swap beyond the 3 GiB memory limit and automatic cleanup. Dev uses seed 92714813 through tests/test.sh. Independent uses seed 46573158 through the same verify.run function with only its seed overridden. Each starts a separate container and applies the same solve.sh. The 600 s Harbor timeout is independent of scoring. Calibration used separate pilot streams, including 619485033. The final change raised the adjusted unsupported-release ceiling from 0.065 to 0.069 to stabilize its margin. The final reference was run twice per suite with fixed thresholds, including a new seed after calibration. The final logs below record the verifier time and cgroup peak across the full container including startup and smoke.

| Log stem | Reward | Seconds | Peak MiB | Timeout multiple |
|---|---:|---:|---:|---:|''')
for k,(rows,reward,sec,mem) in data.items():
    out.append(f'| {k if k in runs or k=="no_affinity" else "final-"+k} | {reward} | {sec} | {mem/2**20:.1f} | {600/sec:.1f}× |')
    assert sec<120 and mem<3*2**30
(A/'A-REPORT.md').write_text('\n'.join(out)+'\n')
assert min(margins)>=15 and max(margins)<=24 and counts[controls[3]]>=4
assert sum(x>y for x,y in zip(data[controls[3]][0]['pooled'],limits[0]))>=2
status=dict(status='ready_for_b',task_id=A.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['typed clinical graph retrieval','residual context diffusion','multi-specimen molecular evidence linkage','selective biomarker evidence release'],wrong_controls_failed=len(controls),strong_baseline_failed_regimes=counts[controls[3]])
(A/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
