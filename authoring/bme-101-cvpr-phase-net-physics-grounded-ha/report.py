from pathlib import Path
import json, hashlib, re, tomllib

root=Path(__file__).resolve().parent
seed=json.loads((root/'seed_spec.json').read_text())
task=root.parents[1]/'tasks'/root.name
public=sorted([task/'task.toml',task/'instruction.md',*(task/'environment').rglob('*')])
banned=r'phase.?net|[a-z]+://|bo zhao|dan guo|junzhe cao|yong xu|bochao zou|tao tan|yue sun|zitong yu|CVPR|arxiv|biorxiv|github|gitlab|/data/shared|zhousongtang|shiqilong|hongyisen|stallone|labdata|spark-7873|pypi.tuna|mirrors.tuna|tsinghua|hf-mirror|aliyun|\bdoi\b|2509\.24850|b0a5bfe414df|physics.grounded harmonic|conference on computer vision'
for p in task.rglob('*'):
    assert not p.is_symlink()
    if p.is_file():
        data = p.read_text()
        assert not re.search(banned,str(p.relative_to(task))+' '+data, re.I),p
        if p.suffix=='.py':
            compile(data,str(p),'exec')
meta=tomllib.loads((task/'task.toml').read_text())
assert meta['environment']['gpus']==0 and 'environment' not in meta['verifier']
assert hashlib.sha256((task/'environment/core.py').read_bytes()).hexdigest() in (task/'tests/verify.py').read_text()
hashes='\n'.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(task)) for p in public if p.is_file())
handoff="""# Public handoff

The public surface is exactly the eight regular files below. Paths are relative to the task directory. The Docker build copies only the contract and Python files into the working directory. The CPU image requires no compose override or package installs. The single smoke input exercises the interface on eight constant frames.

The file inspection and case-insensitive content scan found zero provenance or anonymity leaks. Checks covered source titles, methods identifying the release, authors, venue, identifiers, URLs, host identities, shared paths, mirror strings and hidden archive metadata. The task contains no symlinks, archives, datasets, snapshots, credentials or checkpoint files. The assigned task directory name stays outside the agent workspace. Preserve the tests and solution as private evaluation material.

## SHA-256

```text
"""+hashes+"\n```\n"
(root/'PUBLIC-HANDOFF.md').write_text(handoff)

def read(tag):
    raw=(root/'runs'/(tag+'.log')).read_text()
    data=json.JSONDecoder().raw_decode(raw[raw.index('{'):])[0]
    for key in ['verify_ns','memory_peak','reward']:
        data[key]=float(re.search('^'+key+' (.*)$',raw,re.M)[1])
    return data

tags='oracle1 oracle2 nop standalone_bypass decoupled_or_static strong_competent_baseline independent_chirp hybrid short-window robust_chirp'.split()
runs={tag:read(tag) for tag in tags}
ref=runs['oracle1']
assert ref['cases']==runs['oracle2']['cases']
assert read('reproduction')['reward']==1
assert (task/'tests/core.py').read_bytes()==(task/'environment/core.py').read_bytes()
for f in ['spatial.py','temporal.py']:
    assert (root/'b-controls/chirp'/f).read_bytes()==(root/'a-controls/independent_chirp'/f).read_bytes()
assert (root/'a-controls/hybrid/spatial.py').read_bytes()==(task/'solution/spatial.py').read_bytes()
assert (root/'a-controls/hybrid/temporal.py').read_bytes()==(root/'b-controls/chirp/temporal.py').read_bytes()
families=[f'R{i:02}' for i in range(1,13)]+['pooled']
def cells(run,f):
    return [c for c in runs[run]['cases'] if c['family']==f]
def misses(run,f):
    return ''.join(letter for letter,c in zip('IPSRB',cells(run,f)) if not c['passed'])
def multi(run):
    return sum(len(misses(run,f))>=2 for f in families[:-1])
def row(*a):
    return '| '+' | '.join(map(str,a))+' |\n'
def table(*a):
    return row(*a)+row(*['---']*len(a))
slow=max(runs[k]['verify_ns']/1e9 for k in tags[:2])
r=f"""# Role A verification after independent chirp repair

The original independent chirp control passed 66/66 in runs/reproduction.log. Its two Python sources were preserved byte for byte. The new acquisition schedule retains the same 48 seeded cameras and pulse trajectories. Each complete loss now lasts 12–21 frames, up from 4–10. At a six-frame delay some predictions must span much of a beat without a fresh sample. The public upper bound is 30 frames. All five errors are scored both per regime and pooled. The former limits were too permissive even for short-window estimates.

## Measurement path

Each run processes 40,320 RGB exposures at 30 Hz. A private parent checks the workspace firmware digest and uses an identical copy of the released spatial softmax, weighted feature sum, backward difference and causal gated residual. Separate unprivileged workers exchange single observations and results through pipes. An unchanged submission cannot supply the required logits and telemetry. The spectral projection from the editable tracker initializes the reference carrier. Half the recordings drive three semi-implicit damped tissue modes. The remainder calibrate tracking on direct harmonic pulses. See PROVENANCE.md for line references.

The reference eliminates one unknown pulse intercept per frame from a joint weighted optical calibration. It tilts a capped spatial distribution to preserve the estimated common signal. Concentrating mass reduces interference but makes the mixture noisier. After inverting the firmware residual, a shared phase and frequency state drives changing harmonic amplitudes. A six-frame covariance update reconciles the delayed waveform and trailing rate. The estimator must balance noise suppression against rapid changes and prediction through loss. It has no access to private seeds or row identities.

## Verification

Build with `docker build -t bmebench-a-{root.name}:dev tasks/{root.name}/environment` from the benchmark root. From this directory run `bash check.sh`, `bash gate.sh {' '.join(tags)}` and `python3 report.py`. The check verifies the camera domain, full rank, visible interference floor and standardized noise for all 48 recordings, plus eight prefix comparisons and an independent numerical reconstruction of the firmware. Logs are in runs/. Fresh ARM64 CPU containers use two cores, no network and a 3 GiB cgroup limit with swap disabled. No GPU is needed. The 600 s budget gives {600/slow:.2f}× the slower oracle verifier time. Both runs produced identical unrounded scores.

Each full evaluation has 65 continuous checks and one binary interface check. Shape, numeric type, finiteness, logit bounds, the 0.16 weight cap, pulse and bpm ranges and completion within memory and time limits are mandatory. Both oracles passed all hard checks. Percentage headroom does not apply to binary checks. An interface exit at frame zero stops scoring. The memory watchdog samples process PSS every 150 ms and can miss transient peaks. The table uses cgroup peak memory. Process separation is not a malicious-code sandbox. These findings apply to deterministic phantoms. There was no clinical validation or frontier model trial.

"""
r+=table('Run','Passed','Failed','Reward','Seconds','Peak MiB','Pooled misses','Rows missing ≥2')
for k,d in runs.items():
    oracle=k.startswith('oracle')
    assert d['reward']==float(oracle) and d['memory_peak']<3*2**30
    if oracle:
        assert d['counts']['pass']==66 and slow<120
    if k in tags[5:8]:
        assert multi(k)>=4 and len(misses(k,'pooled'))>=2 and d['error'] is None
    r+=row(k,d['counts']['pass'],d['counts']['fail'],d['reward'],round(d['verify_ns']/1e9,3),round(d['memory_peak']/2**20,2),misses(k,'pooled') or ('unscored' if d['error'] else 'none'),multi(k) if not d['error'] else 'unscored')
r+="""
The nop and standalone controls leave the two required entry points untouched. The static control lacks adaptive tracking. The strong baseline combines robust color regression, adaptive spatial weighting and regularized chirp tracking. The independent chirp uses recursive site calibration and three-harmonic local nonlinear fitting. The hybrid pairs that tracker with the oracle spatial module to isolate temporal discrimination.

I, P, S, R and B denote regional interference, pulse, slope, rate and blackout respectively. Each cell lists failed axes.

"""
r+=table('Row',*tags[4:])
for f in families:
    r+=row(f,*[misses(k,f) or 'none' for k in tags[4:]])
r+='\n## Oracle value / ceiling (headroom)\n\nLimits were frozen at 1.22 times the development oracle rounded to four decimals. Headroom is 100 × (1 − value / ceiling). Comparisons use unrounded values.\n\n'
r+=table('Row','Regional','Pulse','Slope','Rate','Blackout')
s=(task/'environment/CONTRACT.md').read_text()
margins=[]
for f in families:
    vals=[]
    for c in cells('oracle1',f):
        v,l=c['value'],c['limit']
        m=100*(1-v/l)
        assert 15<=m<=24 and .15<=l/v-1<=.24
        margins.append(m)
        vals.append(f'{v:.7f} / {l:.4f} ({m:.2f}%)')
    if f!='pooled':
        assert row(f,*[f"{c['limit']:.4f}" for c in cells('oracle1',f)]) in s
    else:
        assert [float(x) for x in re.findall(r'\| (0\.\d+) \|$',s.split('Each hidden regime')[0],re.M)]==[c['limit'] for c in cells('oracle1',f)]
    r+=row(f,*vals)
r+='\n## Pooled comparison\n\n'+table('Run','Regional','Pulse','Slope','Rate','Blackout')
for k in tags[:1]+tags[4:]:
    r+=row(k,*[f"{c['value']:.8f}" for c in cells(k,'pooled')])
(root/'A-REPORT.md').write_text(r)
status={k:seed[k] for k in ('task_id','subdomain','stack','repo_url')}
status.update(status='ready_for_b',gpu_required=False,commit_sha=seed['head_sha'],
    real_system_mechanisms=['Regional optical absorption and calibrated spatial weighting','Causal gated readout with first differences','Driven compliant tissue modes and fixed-delay waveform and rate estimation'],
    wrong_controls_failed=len(tags)-2,strong_baseline_failed_regimes=multi('strong_competent_baseline'))
(root/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
print(min(margins),max(margins))
