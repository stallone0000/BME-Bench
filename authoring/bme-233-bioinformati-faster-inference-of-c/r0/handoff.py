import hashlib,json,re
from pathlib import Path
s=json.loads(Path('seed_spec.json').read_text())
root=Path('../../tasks')/s['task_id']
allfiles=sorted(p for p in root.rglob('*') if p.is_file())
pub=[p for p in allfiles if p.relative_to(root).parts[0] in {'environment','instruction.md','task.toml'}]
assert len(pub)==9
for p in allfiles:
    assert not p.is_symlink()
    z=p.read_text().lower()
    for word in ['shiqilong','stallone','hongyisen','zhousongtang','spark-7873','labdata','/data/shared','pypi.tuna','mirrors.tuna','tsinghua.edu','hf-mirror','aliyun','github','gitlab','biorxiv','arxiv','10.1093','10.1101','momi','demestats','bioinformatics',s['title'].lower(),s['head_sha']]:
        assert word not in z,(p,word)
    if p.name!='NOTICE':
        assert not re.search(r'dilber|terhorst|liang|junyan|jthlab|2024\.03\.26\.586844',z)
assert (root/'solution/NOTICE').read_bytes()==Path('MIT.txt').read_bytes()
hashes='\n'.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(root)}' for p in pub)
Path('PUBLIC-HANDOFF.md').write_text(f"""# Public handoff

All {len(pub)} public files are listed below relative to the task root. SHA-256 was computed over raw bytes after the final build. No public attribution, paper identifiers, repository links, host or user names, internal paths, mirrors, caches, links or archives were found. The complete task tree was also checked for forbidden host and mirror strings. The required MIT notice travels in the private solution bundle. Keep the solution and tests outside the agent build context.

```text
{hashes}
```

The CPU-only image exposes one shape fixture. Keep the public files byte-for-byte unchanged. The grader pins the package initializer and operators and requires edits to both starter modules.
""")
def load(name):
    log=Path('evidence/'+name+'.log').read_text()
    return json.loads(log.strip().splitlines()[-1]),float(re.search('reward=(.*)',log)[1]),log
def values(a):
    return ' / '.join(f'{x:.6f}' for x in a)
def row(channel,x,y):
    return f'| {channel} | {x:.6f} | {100*(1-x/.56):.2f}% | {y:.6f} | {100*(1-y/.72):.2f}% |'
names=['Value','Size A','Size B','A→B','B→A']
report="""# Role A engineering report

## Scope and execution

A two-population site frequency spectrum block evolves under continuous gene flow and changing diploid sizes. The original closure, drift, mutation and downsampling matrices are used in every run. The immutable package builds both migration directions from the cleaned source. The submitted migration module must produce transmission of existing variants and the first-order mutation spectrum with four demographic sensitivities each. The wrapper contracts full responses against sparse and dense partial likelihoods. The submitted lift module must also provide a rank-constrained transmission cache and tangent representation. The log response of the de novo background couples errors in the base transfer back into the four derivative scores. The common frames impose a storage tradeoff among five distinct ascertainment panels. See PROVENANCE.md for the exact paper and source map.

The finite-sample closure is signed. No positivity projection is valid here. The scientific invariants are absorption at both monomorphic states without mutation, the unfolded coordinate system, chronological propagation through all discontinuities, calibrated response in the submitted subspaces and finite first derivatives. No human data, clinical risk threshold or inference about real people is involved.

The task uses the approved ARM64 compbio image without a GPU reservation. The sparse builders and small dense actions need no JAX compilation or additional installs. Harbor 0.28.0 accepted task.toml via TaskConfig. Runs used Docker directly with networking disabled, a 3 GiB cgroup ceiling, two CPUs, the four specified thread settings, automatic removal, and the exact required dev tag. The public image and no hidden files are built from environment/. The private run and batch scripts reproduce the commands. The final dev image was removed.

## Reference and verifier

The oracle integrates a reduced segregating-state system with an affine column and four forward sensitivities in local epoch coordinates. The verifier builds a separate full-state problem with both absorbing states and an unscaled mutation inflow in generations. Both integrations use DOP853 at different tolerances. An independent constant-phase audit with three noncommuting exponentials and complex-step perturbations in audit.py found maximum scaled discrepancy 1.43e−11 or less. A directional difference also checked the joint projection gradient (evidence/audit.log).

Weighted tangent regression determines the coefficients given two frames. The reference starts from two adaptive alternating fits, differentiates through the panel-specific projectors and background correction, then uses row-dependent curvature scaling and a sequence of smooth maximum objectives. The grader checks the decoded regression independently by weighted orthogonal projections. It calculates all five scores from exact reference targets. It does not compare bases to an answer key. In development, simple mean-square compression admitted a strong alternating solver. Adding a moving rank-r representation, peak cell errors and background contrast broke that shortcut. A power-norm continuation variant of the analytic joint projection solver was also competitive. There is no claim that an independently developed equivalent optimizer will fail.

One worker evaluates the twelve histories in a fresh directory. Only the four package files participate. Hashes protect the two unchanged sources and reject either untouched stub. The worker captures the full uncompressed block on the normal evaluation path. The parent checks all arrays independently. The integration gate covers the unchanged-workspace bypass. This is not an OS security boundary against arbitrary malicious root code.

## Deterministic measurements

Development uses seed 202701. The independent stress generator in stress.py uses seed 8104519, reverse fixture order, swapped sample sizes, swapped directional and population schedules, fresh randomized epoch lengths and independently perturbed endpoint sizes and migration rates. It changes the observation law and probes, including an all-ones column and an edge cell. It shares the twelve regime families. Neither verification uses seed-dependent solution choices.

Headroom is 100 × (limit − measured) / limit. Each pooled ceiling is 0.560. Each individual history must meet 0.720 on all five channels. The worst column is the maximum over histories. Hard numerical validity has no graded slack.

| Suite and channel | Mean | Margin | Worst | Margin |
|---|---:|---:|---:|---:|
"""
runs=[]
for suite in ['dev','stress']:
    result=load(suite+'1')[0]
    for k in '12':
        obj,reward,log=load(suite+k)
        assert obj==result and reward==1
        runtime=float(re.search('seconds (.*)',log)[1])
        mb=int(re.search('peak=(.*)',log)[1])/2**20
        err=max(float(line.split()[-1]) for line in log.splitlines() if re.match(r'^\d+ \[',line))
        runs.append(f'| {suite}{k} | {runtime:.3f} | {600/runtime:.1f}× | {mb:.2f} | {err:.3g} | 1.0 |')
    for name,x,y in zip(names,obj['mean'],obj['worst']):
        assert .15<=1-x/.56<=.24 and .15<=1-y/.72<=.24
        report+=row(suite+' '+name,x,y)+'\n'
report+="""
| Run | Verifier s | Timeout factor | Cgroup peak MiB | Max scaled dynamics error | Reward |
|---|---:|---:|---:|---:|---:|
"""+'\n'.join(runs)+"""

Both consecutive pairs produced byte-identical result records. Each passed 12/12 histories plus the pooled gate, all nine array checks, the 2e−8 scaled evolution test, the 1e−8 frame and tangent checks, the 1e−8 minimum central singular value, and the 2e−8 weighted calibration test. The cache has 10dr + 5r² scalars for five d by d responses plus separate uncompressed branch rows. The shape fixture is the only public example.

## Controls

All controls run through a-controls/install.sh. The standalone entry point bundles its own copy of the math outside the package and computes all eight outputs on the smoke input. Static and strong controls get the same accurate dynamics as the reference. Static takes frames from the unweighted value matrix and fits all required tangent blocks. Strong uses two spectral starts, 60 alternating panel-weighted sweeps per start with dynamic channel balancing, the exact derivative of the joint residual, then 30 reweightings with up to 30 limited-memory quasi-Newton steps each. It tracks the best observed peak across inner steps. Its failure is quantitative. All scores below are in channel order value, size A, size B, A→B, B→A.

| Control | Pooled scores or gate | Failed individual histories | Reward |
|---|---|---:|---:|
"""
for control in ['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']:
    obj,reward,_=load(control)
    assert reward==0
    missing='scores' not in obj
    failed='n/a' if missing else sum(max(v)>.72 for v in obj['scores'])
    report+=f"| {control} | {'untouched package' if missing else values(obj['mean'])} | {failed} | 0.0 |\n"
report+="""
| Regime | Strong control scores | Failed axes |
|---|---|---:|
"""
families=['Direction reversal','Brief A bottleneck','Parallel growth','Unequal samples and delayed exchange','Near-balanced isolation and contact','Old B contraction','Rebound in both sizes','High reverse flow','Short asymmetric A crash','Alternating exchange windows','Ancient joint bottleneck','Staggered founder events']
counts=[]
for i,(fam,vals) in enumerate(zip(families,obj['scores'],strict=True),1):
    counts.append(sum(x>.72 for x in vals))
    report+=f'| {i}. {fam} | {values(vals)} | {counts[-1]} |\n'
assert min(counts)>=2 and min(obj['mean'])>.56
report+="""
Full precision arrays are retained in evidence/*.log. The controls and held-out checks are local engineering evidence. No blind frontier-agent trial was run. The next independent evaluation is Role B.
"""
Path('A-REPORT.md').write_text(report)
status=dict(status='ready_for_b',task_id=s['task_id'],subdomain=s['subdomain'],stack=s['stack'],gpu_required=False,repo_url=s['repo_url'],commit_sha=s['head_sha'],real_system_mechanisms=['finite-sample drift and directed continuous migration','truncated mutation spectrum and adjoint likelihood transport','four demographic and mixed mutation sensitivities','rank-constrained transfer and tangent calibration under background change'],wrong_controls_failed=4,strong_baseline_failed_regimes=sum(n>=2 for n in counts))
Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
