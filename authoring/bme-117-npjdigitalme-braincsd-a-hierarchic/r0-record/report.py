from pathlib import Path
import ast, json, hashlib, re, math, tomllib
a=Path(__file__).resolve().parent
seed=json.loads((a/'seed_spec.json').read_text())
t=a.parents[1]/'tasks'/a.name
axes=['Retained','Censored','Run','Windows','Change','Cohort']
caps=ast.literal_eval((t/'tests/limits.py').read_text().split('=',1)[1].strip())
cases=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','oracle1','oracle2']
meta={}
out={}
for name in cases:
    lines=(a/'results'/(name+'.log')).read_text().splitlines()
    meta[name]=dict(line.split('=') for line in lines[-3:])
    assert float(meta[name]['reward'])==float(name.startswith('oracle'))
    if len(lines)>3:
        out[name]=json.loads(lines[0])
        assert out[name]['passed']==[[v<=c for v,c in zip(row,limit)] for row,limit in zip(out[name]['scores'],caps)]
oracle=out['oracle1']['scores']
assert oracle==out['oracle2']['scores']
bad=out[cases[3]]['passed']
count=sum(row.count(False)>=2 for row in bad[:-1])
assert count>=4
margin=[[100*(1-x/c) for x,c in zip(row,limit)] for row,limit in zip(oracle,caps)]
assert all(15<=v<=24 for row in margin for v in row)
worst=max(int(meta[n]['elapsed_ms'])/1000 for n in cases[-2:])
assert worst<=120 and worst*4<=570
assert max(int(m['peak_bytes']) for m in meta.values())<3*2**30
regimes=ast.literal_eval((t/'tests/phantom.py').read_text().split('REGIMES = ')[1].split('def phantom')[0].strip())
labels=[f'R{i+1:02d} {r[0]}' for i,r in enumerate(regimes)] + ['Pooled']
def table(cols,rows):
    return '\n'.join('| '+' | '.join(map(str,line))+' |' for line in [cols,['---']*len(cols),*rows])+'\n'
def add(path,body):
    (a/path).write_text(body)
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
files=sorted(p for p in t.rglob('*') if p.is_file())
banned=r'braincsd|sxr3015|github|gitlab|arxiv|biorxiv|10\.1038|s41746|2511\.05630|npj|Digital Medicine|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun|Xiongri|Jiaqi|\bShen\b|Yichen|Zhenxi|Zhiguo|Leilei|Liling|Lingyan|Shuqiang|Baiying|Demao|Yi Zhong|\b(Wang|Zhang|Zhao|Lei|Liang|Deng|Zhong|Song|Li|Wei)\b|https?://'
for p in files:
    assert not p.is_symlink()
    hits=re.findall(banned,p.read_text(),re.I)
    assert not hits,(p,hits)
    if p.suffix=='.py':
        ast.parse(p.read_text())
public=[p for p in files if p.parent==t or p.is_relative_to(t/'environment')]
assert len(public)==9
assert 'environment' not in tomllib.loads((t/'task.toml').read_text())['verifier']
add('PUBLIC-HANDOFF.md','''# Public handoff

All hashes below use SHA-256 on the final bytes, relative to the task root. The entire task tree was scanned, including the private verifier and solution. No paper, author, venue, repository, preprint, DOI, personal account, machine name, internal path, group or mirror identifiers from the exclusion list were found. All files are plain text. There are no archives, task symlinks, weights or embedded metadata. The image copies only the runtime modules, contract and one miniature interface example. The CPU task has no compose override.

```text
''' + ''.join(f'{digest(p)}  {p.relative_to(t)}\n' for p in public)+'```\n')
body='''# Role A engineering report

## Decision and scope

The task exercises the fMRI-only synthesis branch with missing diffusion imaging. The paper and pinned repository are mapped in PROVENANCE.md. The large training configuration would exceed the budget. We reuse its offline sparse inference kernels with small instrument-calibrated features and the original 200 encoding positions, 160 parcels and six systems. The problem evaluates recovery from simulated measurements. No diagnostic or patient performance is inferred. The seed GPU hint is superseded by the measured CPU result.

## Execution path

The immutable acquisition module uses the official time and check banks, each executing learned-layer operations with deterministic calibration parameters. A position tag selects an echo slope expert. The polarity branch cancels the navigator. The network router then applies a regional gain correction. Signed pairs through GELU realize the calibrated channels. Both forward method ASTs were compared with Network/FC_SC_gen/models/Connect_gen.py and Connect_gen_f.py and matched exactly. Only bank sizes/defaults, imports and comments were adapted in the extracted kernels. In every evaluation the calibrated result must reproduce the pre-echo mixed measurement to absolute 1e-10. Removing the calibrated branches changes that result. The parent checks the two fixed module hashes. It keeps targets and scoring separate from the numerical subprocess, which receives only measured arrays and calibration information. The prescribed modules and method calls are the only path to a score. This process separation assumes compliant task code and is not intended as OS isolation against a hostile root user.

The starter preserves the incompatible spatial outer product, hard atlas pooling and additive two-branch refinement interface with the unavailable encoders replaced by identity maps. A solution must adapt both modules. The verifier independently recomputes temporal Pearson matrices and enforces symmetry, PSD, unit diagonal, range, finite shapes, dtype and signal bounds on all 24 scans.

The phantom uses overlapping hemodynamic responses with undershoots and signed covariance patterns. Each activation interval has a hidden recruitment state. These can change inside a reporting window. Partial volume contamination varies with motion and follows source-specific sub-TR interpolation. There are drift and physiology channels, spin history, thermal noise, sparse transients, regional gaps and volume censoring. Two scans per regime have new anatomy and recruitment. Each also has 24 independent amplitude realizations for a matched repeat target. Distinct subject and repeat targets penalize both loss of individual differences and overfitting the particular scan. Pooling uses RMS at both levels, so no regime can offset a failed row.

## Reference and control design

The reference solves for regional response amplitudes and nuisance loadings jointly. Its matrix-free forward and adjoint pair uses a time-dependent sparse mixing operator. Block-preconditioned conjugate gradients and residual reweighting separate outliers from real responses. An initial population fit supports within-interval Gaussian likelihood routing. A second fit conditions the missing responses on the selected spatial covariances. The generator corrects individual covariance for missing power with local posterior variance estimates and separately propagates centered profile power into the matched cohort covariance. The independent inner-product check on the first scan of each regime gave a maximum relative discrepancy of '''+(a/'results/adjoint.log').read_text().split()[-1]+'''.

The static control uses uncoupled weighted ridge, a network mean fallback for completely absent parcels, bounded amplitudes and static covariance shrinkage. The strong control shares the full sparse inverse, nuisance model, robust fitting, preconditioner and uncertainty correction. It estimates a continuously varying library mixture by nonnegative least squares on each reporting window with shrinkage. Its longer averaging support stabilizes sample covariance but loses rapid state changes. Both controls pass smoke and hard geometry checks. The bypass computes a separate least-squares reconstruction and saves an independent output while leaving the required code unchanged. It and the untouched starter fail at the old atlas method. No frontier agent trial was run.

## Reproduction and resources

Build the environment with Docker using tag `bmebench-a-'''+a.name+''':dev`. Run `check.sh` in this directory. The logs in results/ contain the full scores, checks, elapsed milliseconds, reward and cgroup memory peak. Runs use fresh ARM64 containers with --rm, --network none, two CPUs, a 3 GiB hard memory and swap total, and no GPU. The Docker image ID is recorded in build.log. Timings include verifier startup and grading and exclude smoke. The oracle score arrays were exactly equal in two consecutive runs. The slower run took '''+f'{worst:.3f} s, allowing {600/worst:.1f}× at the 600 s Harbor timeout and {570/worst:.1f}× at the internal limit.'+'''

'''
rows=[]
for n in cases:
    m=meta[n]
    fp=out[n]['passed'] if n in out else None
    rows.append([n,m['reward'],int(m['elapsed_ms'])/1000,round(int(m['peak_bytes'])/2**20,2),'pass' if fp else 'atlas interface',fp[-1].count(False) if fp else 'n/a',sum(r.count(False)>=2 for r in fp[:-1]) if fp else 'n/a'])
body+=table(['Run','Reward','Seconds','Peak MiB','Hard checks','Pooled axes failed','Regimes failing ≥2'],rows)
body+='''\n## Binding limits

Headroom is 100 × (limit − error) / limit. Limits were rounded to four decimals after multiplying pilot values by 1.22. Geometric and schema checks are exact pass/fail gates with the public numerical tolerances. The oracle passed all 24 scans and all 78 inequalities on both runs. The resource limits are guardrails, separate from the competitive metrics.

'''
body+=table(['Pooled axis','Oracle','Limit','Headroom','Static','Strong','Strong result'],[[ax,f'{oracle[-1][j]:.8f}',caps[-1][j],f'{margin[-1][j]:.2f}%',f'{out[cases[2]]["scores"][-1][j]:.8f}',f'{out[cases[3]]["scores"][-1][j]:.8f}','pass' if bad[-1][j] else 'fail'] for j,ax in enumerate(axes)])
body+='\n### All regime headrooms in percent\n\n'+table(['Condition',*axes],[[label,*[f'{v:.2f}' for v in row]] for label,row in zip(labels,margin)])
body+='\n### Strong control by condition\n\n'+table(['Condition',*axes],[[label,*['pass' if v else 'FAIL' for v in row]] for label,row in zip(labels,bad)])
body+='\n### Reference errors\n\n'+table(['Condition',*axes],[[label,*[f'{v:.8f}' for v in row]] for label,row in zip(labels,oracle)])
add('A-REPORT.md',body)
status=dict(status='ready_for_b',task_id=a.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['sparse temporal and network expert calibration of multi-echo fMRI','joint recovery of mixed and censored regional time courses','recruitment-conditioned whole-run and dynamic Pearson connectivity','matched-cohort covariance synthesis'],wrong_controls_failed=4,strong_baseline_failed_regimes=count)
add('A-STATUS.json',json.dumps(status,indent=2)+'\n')
print('File count',len(files),'headroom range',min(map(min,margin)),max(map(max,margin)))
