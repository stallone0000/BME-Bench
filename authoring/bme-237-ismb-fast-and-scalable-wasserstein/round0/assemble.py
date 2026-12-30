import json,re,hashlib,math,ast
from pathlib import Path
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
public=sorted(f for f in (t/'environment').rglob('*') if f.is_file())+[t/'instruction.md',t/'task.toml']
for f in t.rglob('*'):
    assert not f.is_symlink()
    if f.is_file():
        content=f.read_text()
        assert not re.search(r'github|gitlab|shiqilong|spark-7873|hongyisen|zhousongtang|stallone|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua|hf-mirror|aliyun|w1ot|poseidon|arxiv|biorxiv|wasserstein|ismb|\b(Chen|Hu|Huang)\b|doi:|2411\.00614',content,re.I),f
        if f.suffix=='.py': ast.parse(content)
(a/'PUBLIC-HANDOFF.md').write_text('''# Public handoff

All public files are listed below relative to the task directory. SHA-256 covers the exact file bytes. Content review and a recursive text scan of the full task found zero paper or repository identifiers, personal or host identifiers, shared paths, mirror URLs or other anonymity leaks. The license is the unmodified generic GPL text. No archives, external downloads or links to the private checkout are included. Only smoke.py is a public example.

```text
'''+''.join(f'{sha(p)}  {p.relative_to(t)}\n' for p in public)+'```\n')
src=(t/'tests/verify.py').read_text()
pool,cap=[ast.literal_eval(z) for z in re.findall(r'^(?:POOL|MAX) = np.array\((.*)\)',src,re.M)]
spec=(t/'environment/CONTRACT.md').read_text()
labels='Cell Mean Local Dose Detector'.split()
for label,c,l in zip(labels,pool,cap):
    assert f'|{label}|{c:.5f}|{l:.5f}|' in spec
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
trials=['dev1','dev2','stress1','stress2']
def read(name):
    lines=(a/(name+'.log')).read_text().splitlines()
    assert len(lines)==17,(name,len(lines))
    rows=[[float(x) for x in line.split()[2:7]] for line in lines[:12]]
    metrics=[[float(x) for x in l.split()[1:]] for l in lines[12:14]]
    for i,items in enumerate(zip(*rows)):
        assert abs(math.sqrt(sum(v*v for v in items)/12)-metrics[0][i])<1e-12
        assert max(items)==metrics[1][i]
    ms,mem,reward=[float(x.split()[1]) for x in lines[-3:]]
    assert mem<3*2**30 and ms<120000 and reward==int(name in trials)
    return rows,metrics,ms/1000,mem/2**20,reward
runs={key:read(key) for key in trials+controls}
assert runs['dev1'][:2]==runs['dev2'][:2] and runs['stress1'][:2]==runs['stress2'][:2]
d=runs['dev1'][1]
s=runs['stress1'][1]
doc='''# Role A engineering report

The task extends the source solver's distance stage for a deterministic pooled single-cell imaging assay. See PROVENANCE.md for the paper and exact source correspondence. The reference reconstructs a 48-dimensional phenotype at nine doses for 230,400 representative cells across 36 plates. Each plate has its own frozen dual witness. The 12 regimes vary marker polarity, optical blur, exposure overlap, count depth, response strength, cooperativity, half-response and phenotype texture. Each has three independently seeded plates. All data are phantoms. The suite uses no patient records, external weights or downloaded assay data.

The retained linear orthogonalization, activation and neural network run both in the prediction process and in trusted verification. Geometry.field preserves the upstream autograd direction and Geometry.transport applies the source displacement operator. Both the control rank and the clean detector probabilities depend on this model. The verifier reconstructs the actual marker tensor from distances and re-evaluates the neural detector on it. Only the edited upstream distance module is staged with the byte-checked frozen path. An external optimizer is ignored. Verification uses a separate process with numeric files, a fixed CPU budget and no GPU. The Docker main process remains root.

The solver estimates gate response from mixed detector means, then jointly fits smooth log-amplitude, log-midpoint and log-cooperativity fields. It treats each well as a mixture and integrates both noisy detector laws. Analytic histogram derivatives, damped Fisher updates, coarse-to-fine frequency regularization and order projection couple the inverse problem. A fit that blurs neighboring responses can improve noise tolerance but loses local change. Matching individual noisy bins can spoil saturation, interpolation and clean distribution fidelity. No stochastic training is involved.

## Verification

Run check.sh with the variant names below after building the specified task development image. Each invocation uses --rm, two CPUs, the four thread limits set to two, no network, and a hard 3 GiB cgroup limit without swap. The frozen development roots are 42516–42518. The independent stress roots are 80419527–80419529. Each root is combined with the zero-based regime index. The stress copy differs only in the root seed. Earlier pilot runs exposed a narrow local margin on single replicates, prompting a coarse-to-fine fit and replicate averaging before the final fresh suite. Raw logs are adjacent. The two runs of each suite agree exactly on all 60 regime results and both aggregate vectors.

|Run|Reward|Verifier seconds|Peak MiB|600 s factor|
|---|---:|---:|---:|---:|
'''
for key,(_,metrics,sec,mem,reward) in runs.items():
    doc+=f'|{key}|{reward:.1f}|{sec:.3f}|{mem:.1f}|{600/sec:.1f}×|\n'
doc+='''
## Continuous locks

Errors are lower-is-better. Headroom is 100 × (limit − observed) / limit. The worst column group uses the maximum over the 12 regimes, separately for each metric.

|Lock|Metric|Limit|Dev|Margin|Fresh|Margin|
|---|---|---:|---:|---:|---:|---:|
'''
for j,limits in enumerate((pool,cap)):
    for i,c in enumerate(limits):
        x,y=d[j][i],s[j][i]
        mx,my=[100*(1-v/c) for v in (x,y)]
        assert 15<=mx<=24 and 15<=my<=24
        doc+=f'|{["Pooled","Worst"][j]}|{labels[i]}|{c:.5f}|{x:.8f}|{mx:.2f}%|{y:.8f}|{my:.2f}%|\n'
doc+='''
Each oracle run passed 36/36 schema and finite-value checks and all range, positivity, order and dose checks, with zero violations permitted. Discrete checks have no percentage slack. A separate audit (a-controls/audit.py, audit.log) on one replicate of each regime in both suites confirmed zero error for the true field and rejected nonfinite, negative, dose-reversed, wrong shape, wrong dtype, over-range and rank-reversing fields. Direct marker and analytic detector checks bounded mass, score and unit-gradient discrepancies by 1.1e-15, 1.3e-14 and 6.7e-16 respectively.

## Negative controls

The unchanged starter returns zero. The standalone bypass installs the full alternative solver as a separate program while leaving the integrated module unchanged. The static solver estimates gate means, projects to monotone doses and interpolates. The strong control uses the exact neural geometry, both detector likelihoods, a gate-level dose search, full exposure mixing, a 35-coefficient spatial fit with correlated dose regularization and analytic damped updates, followed by per-cell nonlinear Hill fitting and order constraints. Its flexible exposure fit is only reconciled with pharmacodynamics after the inversion.

|Control|Cell|Mean|Local|Dose|Detector|Regimes failing ≥1 / ≥2|Reward|
|---|---:|---:|---:|---:|---:|---:|---:|
'''
for name in controls:
    rows,metrics,_,_,reward=runs[name]
    failures=[[labels[i] for i,v in enumerate(row) if v>cap[i]] for row in rows]
    anyfail=sum(bool(f) for f in failures)
    multiple=sum(len(f)>=2 for f in failures)
    doc+=f'|{name}|'+''.join(f'{v:.9f}|' for v in metrics[0])+f'{anyfail} / {multiple}|{reward:.1f}|\n'
assert multiple>=4 and sum(x>l for x,l in zip(metrics[0],pool))>=2
doc+='\nStrong control by regime, with failed local ceilings.\n\n|Regime|Cell|Mean|Local|Dose|Detector|Misses|\n|---|---:|---:|---:|---:|---:|---|\n'
for i,row in enumerate(rows):
    doc+=f'|{i}|'+''.join(f'{v:.9f}|' for v in row)+(', '.join(failures[i]) or 'None')+'|\n'
doc+='\nThe strong-baseline count in A-STATUS uses only regimes failing at least two ceilings. No live frontier-model trial was performed. These are mechanical controls.\n'
(a/'A-REPORT.md').write_text(doc)
seed=json.loads((a/'seed_spec.json').read_text())
status=dict(status="ready_for_b",task_id=a.name,subdomain="T05_CSB",stack="compbio-gpu",gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['orthogonal neural potential and input gradient','cell-specific nonnegative transport','mixed population optical histograms','order-preserving dose calibration'],wrong_controls_failed=4,strong_baseline_failed_regimes=multiple)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
