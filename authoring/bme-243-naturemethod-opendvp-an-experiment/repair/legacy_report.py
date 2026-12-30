from pathlib import Path
import sys,json,re,hashlib,ast
a=Path(__file__).parent
t=Path(sys.argv[1])
seed=json.loads((a/'seed_spec.json').read_text())
hidden=(t/'tests/grade.py').read_text()
pool,worst=[ast.literal_eval(re.search(r'^'+name+r' = np.array\((.*)\)',hidden,re.M)[1]) for name in ['LIMIT','WORST']]
public=[t/'instruction.md',t/'task.toml',*sorted((t/'environment').rglob('*'))]
ban=r'(?i)nimo|coscia|fritzsche|valdes|trinh|pentimalli|klingeberg|schallenberg|klauschen|herse|florian|rajewsky|opendvp|deep visual|nature methods|doi\b|biorxiv|arxiv|github|gitlab|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun|10\.1038|s41592'
for p in t.rglob('*'):
    assert not p.is_symlink()
    if p.is_file():
        assert not re.search(ban,str(p.relative_to(t))+'\n'+p.read_text()),p
        if p.suffix=='.py':ast.parse(p.read_text())
(a/'PUBLIC-HANDOFF.md').write_text('''# Blind workspace inventory

The entries below cover every file in environment plus the task manifest and instructions. SHA-256 paths are relative to the task directory. The public files contain no paper or repository identifiers, named authors, institutional attribution, host, account, private paths or mirror URLs. The entire task tree was also scanned, including the solution and tests. All regular files are text. No bundled archives or symlinks. The MIT notice is held with the private source record and must accompany any redistribution.

```text
'''+''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(t))+'\n' for p in public if p.is_file())+'```\n')
names=['dev1','dev2','stress1','stress2','nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
data={}
for k in names:
    line,reward,peak=(a/'results'/(k+'.log')).read_text().splitlines()[-3:]
    d=json.loads(line)
    assert float(reward)==int(k in names[:4])
    d.update(peak=int(peak),reward=reward)
    d['worst']=list(map(max,zip(*d['regime'])))
    d['failed']=[sum(x>y for x,y in zip(row,worst)) for row in d['regime']]
    data[k]=d
for x,y in [('dev1','dev2'),('stress1','stress2'),('nop','standalone_bypass')]:
    for field in ('digest','regime','pooled'):
        assert data[x][field]==data[y][field]
assert data['dev1']['digest']!=data['stress1']['digest']
strong=data[names[-1]]
kills=sum(x>=2 for x in strong['failed'])
assert kills>=4
metrics=['Response','Missing','Interference','Clean','Contrast','Spatial']
regimes=['Broad domains','Mixed short domains','Stochastic loss','Large loading shifts','Elution ripple','Window shifts','Ion interference','Focal programs','Fragmented niches','Broad fields and censoring','Mixed band and loss','Combined stress']
out=['''# Role A verification

## Scope and integration

Stage 0 passed. The pinned computational workflow can be exercised on CPU without a slide scanner, raw spectrum search engine, downloaded model or patient files. See PROVENANCE.md and UPSTREAM-LICENSE. The task isolates the quantitative neighborhood analysis after imaging and identification. It is a synthetic inverse problem extending the study. No clinical validity or reproduction of the reported patient effect sizes is claimed.

Each of 36 paired assays contains two spatially separate sections, 216 regions with 100-cell composition vectors, three sampled niches, 720 target groups before QC and a contaminant. Hidden signals mix cell populations on the linear scale with section-specific expression, spatially correlated sparse programs and local variation. Instrument load, elution ripple and isolation-window error are superimposed with intensity censoring, intermittent losses, positive interference and measurement noise. The evaluator retains independent biological and response truth. Profile settings are in tests/phantom.py, with three independent draws per profile. The reference never reads the generator, masks, seeds or hidden parameters at runtime.

Import, contaminant exclusion, sample metadata alignment, AnnData creation, group coverage and protein-axis slicing execute before both extension points. The runner verifies the importer, pipeline and library prefixes against checks.json. The oracle installs both in-place extensions and uses the filtered data in both. It alternates robust spline and isolation-window calibration with spatial low-rank completion, separates sparse biological loadings from response terms by rotation and robust projection, then reconstructs corrected abundances with asymmetric rejection of interference. Niche contrasts and directed eight-neighbor spatial statistics are recomputed from the same output. There is no independently tunable endpoint submission.

## Execution

Harbor's Task parser accepted the v1 manifest. The local gate used manual Docker on ARM64 with the specified base, development tag, no network, 2 CPUs, four thread limits of 2, no GPU, and a 3 GiB cgroup with swap disabled. The image retained root and the worker ran separately with restricted access. The sole smoke fixture passed on both starter and reference. Rebuild from environment with tag bmebench-a-bme-243-naturemethod-opendvp-an-experiment:dev. Use run.sh oracle, run.sh oracle 8917349 or run.sh with the corresponding control basename. The independent suite changes only the root entropy from 670223 to 8917349, after threshold selection. It is a seed holdout under the same physical profiles. No live frontier-agent trial was performed.

| Run | Reward | Seconds | Cgroup peak MiB | Failed regimes | Regimes failing ≥2 |
|---|---:|---:|---:|---:|---:|''']
for k,d in data.items():
    out.append(f"| {k} | {d['reward']} | {d['seconds']} | {d['peak']/2**20:.2f} | {sum(x>0 for x in d['failed'])} | {sum(x>=2 for x in d['failed'])} |")
dur=max(data[k]['seconds'] for k in names[:4])
assert dur<=120 and max(d['peak'] for d in data.values())<3*2**30
out.append(f"""
The slowest reference verification took {dur:.2f} s, leaving a {600/dur:.2f}× timeout ratio. GPU use was zero. The logs under results contain unrounded numerical scores and SHA-256 digests of concatenated little-endian output arrays. Both repeated runs matched byte for byte per suite, as did all per-regime and pooled values.

* Development digest `{data['dev1']['digest']}`
* Independent digest `{data['stress1']['digest']}`

## Calibration

Margin is 100 × (ceiling − error) / ceiling. Each worst value is the maximum regime mean on that axis, independently. Discrete checks are exact. Both suites passed all 36 assays for matrix count, axis order through the fixed reader, shape, finite float64, response centering, absolute bounds and completion. Both passed the four protected file or prefix checks. Numerical output ranges are physical validity bounds, separate from the twelve performance ceilings.

| Lock | Axis | Ceiling | Development | Margin | Independent | Margin |
|---|---|---:|---:|---:|---:|---:|""")
for key,limits in [('pooled',pool),('worst',worst)]:
    for i,h in enumerate(limits):
        vals=[data[k][key][i] for k in ('dev1','stress1')]
        assert all(15<=100*(1-x/h)<=24 for x in vals)
        out.append(f'| {key} | {metrics[i]} | {h:.4f} | '+ ' | '.join(f'{x:.7f} | {100*(1-x/h):.2f}%' for x in vals)+' |')
out.append('''
## Control evidence

The unchanged starter uses seeded downshifted Gaussian filling. The independent pandas reader and group-median bypass executes on the smoke fixture, leaves the upstream modules untouched and produces the same graded bytes as the starter. The static control removes a run median before the original featurewise imputer. The strong control fits a robust per-run joint radial basis and window model with protein recentering, then iterates clipped missing-value completion with group and composition regression, spectral shrinkage, spatial smoothing and residual blending. It completed the full interface successfully. Its errors come from estimation. A preliminary run under exploratory loose limits passed, so the final gates below were calibrated on the development reference and all controls rerun.

| Control, pooled | Response | Missing | Interference | Clean | Contrast | Spatial | Failed axes |
|---|---:|---:|---:|---:|---:|---:|---|''')
def row(k,values,limits):
    failed=[name for name,x,h in zip(metrics,values,limits) if x>h]
    return '| '+k+' | '+' | '.join(f'{x:.7f}' for x in values)+' | '+', '.join(failed)+' |'
for k in names[4:]:out.append(row(k,data[k]['pooled'],pool))
out.append('''
| Strong control by regime | Response | Missing | Interference | Clean | Contrast | Spatial | Failed worst ceilings |
|---|---:|---:|---:|---:|---:|---:|---|''')
for k,values in zip(regimes,strong['regime']):out.append(row(k,values,worst))
out.append(f'''
The strong control failed {sum(x>0 for x in strong['failed'])} regimes in total and {kills} on at least two simultaneous axes. The public contract specifies the measurement scale and sign, column gauge, coverage equality, acquisition order, coordinates, independent slide boundaries, tie order, detection subsets, direction of contrast, case aggregation and all limits. There is no temporal matching or extrapolation. Only the public interface smoke is included in the image.
''')
(a/'A-REPORT.md').write_text('\n'.join(out))
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['DIA protein-group and metadata alignment in AnnData','neighborhood-specific protein coverage QC','instrument response estimation and censored spatial proteome reconstruction','paired niche contrasts and spatial autocorrelation'],wrong_controls_failed=4,strong_baseline_failed_regimes=sum(x>0 for x in strong['failed']))
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
