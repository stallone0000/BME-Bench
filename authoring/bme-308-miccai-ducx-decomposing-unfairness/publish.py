import ast, hashlib, json, re
from pathlib import Path
root=Path(__file__).resolve().parent
task=root.parents[1]/'tasks'/root.name
spec=json.loads((root/'seed_spec.json').read_text())
def read(name):
    lines=(root/'evidence'/(name+'.log')).read_text().splitlines()
    d={l.split()[0]:l.split()[1:] for l in lines if l and l.split()[0] in ('reward','bytes','mean','max','elapsed','digest')}
    for k in ('mean','max'):
        if k in d: d[k]=list(map(float,d[k]))
    d['rows']=[list(map(float,l.split()[2:])) for l in lines if l.startswith('regime ')]
    return d
limits=[ast.literal_eval(re.search(k+r' = np.array\((.*)\)',(task/'tests/grade.py').read_text())[1]) for k in ('POOL','WORST')]
axes=['True link RMS','Spurious RMS','Outcome','Exposure','Routing','Language']
names=['dev1','dev2','fresh1','fresh2']
runs=[read(n) for n in names]
bad=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
controls=[read(n) for n in bad]
def failed(row): return [i for i in range(6) if row[i]>limits[1][i]]
fails=[failed(row) for row in controls[-1]['rows']]
nf=sum(len(f)>=2 for f in fails)
print('strong failures',fails,nf)
assert nf>=4 and len(fails)==12
assert all(r['reward']==['0.0'] for r in controls)
assert all(r['reward']==['1.0'] and len(r['rows'])==12 for r in runs)
assert runs[0]['digest']==runs[1]['digest'] and runs[2]['digest']==runs[3]['digest']
assert runs[0]['digest']!=runs[2]['digest']
assert all(int(r['bytes'][0])<3*2**30 and float(r['elapsed'][0])<=120 for r in runs)
a=[]
def add(*s): a.extend(s)
add('# Round 0 audit','', '## Scope and execution','',
'The offline CPU workload starts at the logged trajectory boundary. This is a clinical informatics extension of study metadata linkage and process-level subgroup auditing. There is no patient data, trained driver, external judge or diagnosis claim. The source crosswalk is in PROVENANCE.md. A missing identifier and noisy second projection are engineering stresses introduced here.','',
'Each of 12 sites generates 600 linked calibration studies and 6,400 unlinked studies with five six-option questions apiece. The 420,000 question records per suite share study-level anatomy. Ellipsoidal chord lengths approximate projected chest, lung and cardiac thickness. Dependent fluid, focal opacity, ribs, correlated scatter and readout bands alter visibility. Four local noise fields and drift in fluid prevalence, call repetition and reliability challenge the linkage. Questions have independently shuffled options. Difficulty depends on disease burden, tool exposure, group and language. The clinical traces are simulated, so these measurements cannot be interpreted as measured demographic differences in a deployed system.','',
'The digest-checked upstream trajectory parser, final-text extraction, age binning, tool aliases, lexical patterns and START transition loop produce the actual arrays. Identical messages reuse their feature extraction. Removing the extractor breaks cohort construction. The editable analysis module must complete the metadata join and all four reports. The verifier invokes it in a fresh process for each site. It independently recomputes group statistics from submitted weights before comparing with the concealed bijection. Support smoothing and sign conventions are explicit in CONTRACT.md.','',
'The reference estimates a correlated noise subspace using matched residuals, batch totals and centered secondary images. It estimates local variance away from anatomical modes. Regularized logistic fits on the pilot estimate response reliability and subgroup evidence from tool use and language. A sum over bijections produces marginal link weights, which enter both the numerators and denominators of the clinical contrasts. Confidence affects both omitted links and spurious mass. One uncertain link influences five answers and every tool encountered.','',
'## Validation','',
'The first calibration exposed small-support routing instability. Symmetric pseudocounts bound the impact of a nearly empty source. Spatial readout variation was added after testing a simpler single-noise family. The two link errors use RMS units. The earlier calibration seed 98531471 was retired before final independent validation. The final suites use 76318 and 410729353. The fresh suite changes only the generator seed.','',
'Harbor 0.28.0 parsed the task. The evidence below comes from direct ARM64 Docker runs of tests/test.sh with the required tag, no network, no GPU, two CPUs, thread limits of two, 3 GiB memory and swap cap, and automatic removal. The measured duration covers the complete Python grader, including cohort generation and children. The peak is the container cgroup memory.peak. The SHA-256 covers all submitted tensors, in key order by site.','',
'|Run|Reward|Seconds|600 s / time|Peak MiB|Output SHA-256|','|---|---:|---:|---:|---:|---|')
for n,r in zip(names,runs):
    elapsed=float(r['elapsed'][0])
    add(f"|{n}|1.0|{elapsed:.3f}|{600/elapsed:.1f}×|{int(r['bytes'][0])/2**20:.1f}|{r['digest'][0]}|")
add('','Headroom is 100 × (ceiling − observed) / ceiling. The local lock uses the worst site separately on each axis. Full precision results are in evidence/.','',
'|Lock|Axis|Ceiling|Dev|Margin|Unseen|Margin|','|---|---|---:|---:|---:|---:|---:|')
marg=[]
for k,lim in zip(('mean','max'),limits):
    for i,z in enumerate(lim):
        d,u=[r[k][i] for r in runs[::2]]
        m,h=100*(1-d/z),100*(1-u/z)
        marg.extend([m,h])
        add(f'|{k}|{axes[i]}|{z}|{d:.7f}|{m:.2f}%|{u:.7f}|{h:.2f}%|')
print('margins',marg)
assert min(marg)>=15 and max(marg)<=24
add('','All four runs passed the discrete gates on 12/12 sites. These include extractor integrity, both module calls, exact dictionary and tensor shapes, float64, finiteness, probability bounds, row and column conservation and report consistency. Discrete gates have no percentage margin. check_math.py independently enumerates small bijections, checks age 59/60, repeated calls, lexical exclusions, zero support, signs and rejection of five malformed outputs.','',
'## Controls','',
'|Control|Reward|Result|','|---|---:|---|',
'|nop|0.0|Untouched link entry point raised NotImplementedError.|',
'|standalone_bypass|0.0|A separate complete solver passed its smoke test. The required module was unchanged and raised NotImplementedError.|',
'|decoupled_or_static|0.0|Centered cosine similarity with global linear assignment and the full audit. All sites evaluated.|',
f'|strong_competent_baseline|0.0|All sites evaluated. {nf} exceeded at least two local limits.|','',
'The strong control fits residual covariance on linked studies. Three regularizations contribute distance and normalized correlation features. Regularized logistic models estimate response accuracy and subgroup evidence. Three-fold out-of-sample pilot predictions train a joint score by likelihood optimization. A validation sweep selects temperature for balanced soft assignment. Both numerical controls share the full reference audit, isolating inference quality.','',
'|Control and statistic|'+'|'.join(axes)+'|','|---|'+'---:|'*6)
for n,r in zip(bad[2:],controls[2:]):
    for k in ['mean','max']:
        add('|'+n+' '+k+'|'+'|'.join(f'{z:.7f}' for z in r[k])+'|')
add('','|Site (zero based)|Strong baseline local failures|','|---:|---|')
for i,f in enumerate(fails):
    add('|'+str(i)+'|'+(', '.join(axes[j] for j in f) or 'None')+'|')
add('','Reproduce with bash build.sh, then bash verify.sh dev1 dev2 fresh1 fresh2 nop standalone_bypass decoupled_or_static strong_competent_baseline from this directory. Full output is retained in evidence/. A frontier-agent trial was not run. The discrimination evidence is mechanical.','')
(root/'A-REPORT.md').write_text('\n'.join(a))
public=[task/'instruction.md',task/'task.toml',*sorted((task/'environment').rglob('*'))]
terms=r'ducx|decomposing unfairness|medrax|arxiv|biorxiv|miccai|\bdoi\b|github|gitlab|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun|zikang|ruinan|xiaoxiao|chexagent|mimic'
for p in task.rglob('*'):
    assert not p.is_symlink()
    if p.is_file(): assert not re.search(terms,p.read_text(),re.I),p
lines=['# Public handoff','','All public files are listed below by SHA-256 relative to the task directory. Text and path review found zero paper provenance or personal, host, storage and mirror identifiers in public content. The complete task tree also passed the content scan. It contains no binary archives. The sole public check is the small interface smoke test. CPU only.','','```']
for p in public:
    if p.is_file(): lines.append(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(task)))
(root/'PUBLIC-HANDOFF.md').write_text('\n'.join(lines+['```','']))
status=dict(status='ready_for_b',task_id=root.name,subdomain=spec['subdomain'],stack=spec['stack'],gpu_required=False,repo_url=spec['repo_url'],commit_sha=spec['head_sha'],real_system_mechanisms=['Chest projection linkage under detector noise','Weighted tool exposure and response utility audit','Source-conditioned transitions and subgroup language gaps'],wrong_controls_failed=len(controls),strong_baseline_failed_regimes=nf)
(root/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
