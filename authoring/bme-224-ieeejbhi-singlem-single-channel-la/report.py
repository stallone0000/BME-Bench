from pathlib import Path
import json,re
a=Path(__file__).resolve().parent
def read(name):
    s=(a/'results'/(name+'.log')).read_text()
    raw=[line for line in s.splitlines() if line.startswith('{"pooled"')]
    def get(pat,cast=str):
        v=re.search(pat,s)
        if v:return cast(v[1])
    return dict(json.loads(raw[0]) if raw else {}, reward=get('reward ([0-9.]+)',float), digest=get('packet digest (\\w+)'), elapsed=get('verify seconds ([0-9.]+)',float), mem=get('memory peak ([0-9]+)',int), gpu=get('reserved peak ([0-9]+)',int), peak=get('decoded peak ([0-9.]+)',float), slots=get('decoded nonzeros ([0-9]+)',int))
axes=['W','H','R0','R48']
limits={'pooled':[.77,1.42,.154,.154],'worst':[1.,1.56,.184,.180]}
runs={n:read(n) for n in ['dev1','dev2','unseen1','unseen2']}
controls={n:read(n) for n in ['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','tuned']}
def misses(d):
    return [' '.join(k for k,x,cap in zip(axes,row,limits['worst']) if x>cap) for row in d['groups']]
def fmt(row):
    return ' / '.join('%.7f'%x for x in row)
def margin(x,c):
    return 100*(1-x/c)
for name,r in runs.items():
    print(name,r['reward'],r['digest'],r['elapsed'])
    if 'pooled' in r:
        print([round(margin(x,c),2) for key in limits for x,c in zip(r[key],limits[key])])
for name,r in controls.items():
    print(name,r['reward'],r.get('pooled'),misses(r) if 'groups' in r else '-')
assert all(r['reward']==1 for r in runs.values())
assert all(r['reward']==0 for r in controls.values())
for name in ['dev','unseen']:
    for k in ['groups','digest','pooled','worst']:
        assert runs[name+'1'][k]==runs[name+'2'][k]
assert runs['dev1']['digest']!=runs['unseen1']['digest']
strong=controls['strong_competent_baseline']
failed=sum(bool(row) for row in misses(strong))
assert sum(len(row.split())>=2 for row in misses(strong))>=4
out=["""# Role A verification report

## What is evaluated

The offline transmitter stores at most 164 signed coefficient/index pairs per 464-sample scalp segment. The same 4,100-bit payload must preserve the waveform, 13–50 Hz content and two contextual views offset by 375 ms. Sparse support decisions change overlapping frames and attention across every token. The physical metrics use the trace's ideal real-amplitude sparse projection error as the normalization. W measures excess error and H measures the band residual. R0 and R48 measure the two frozen client outputs in thousandths of a feature unit.

Both editable interfaces are inside the adapted upstream modules. The original frozen CNN, replicated windows, local transformer, bottleneck, global transformer and token projection execute on CUDA. The reference forms both receiver Jacobians, uses a regularized inverse Gram matrix and rank-one elimination with amplitude compensation, then applies batched BFGS on the nonlinear features and physical penalty before integer quantization. This is a benchmark extension of the paper’s channel representation and fast-band preservation problem. It makes no clinical performance claim.

The grader checks immutable source prefixes and weights, CUDA forward hooks during both calls, a differentiable two-view probe and packet constraints. Student code runs in a separate process. A fresh independent receiver built from the frozen portions checks the probe and re-encodes both decoded and original traces with the upstream channel extractor. The packet digest covers all int16 rows restored to generation order. Using a separate file without extending the upstream methods fails before scoring.

## Execution

Harbor 0.28.0 parsed the task configuration. The environment uses the authorized ARM64 base and includes the unmodified GPU compose template. Manual Docker runs requested GPUs with --gpus all. The actual checks used network-disabled, automatically removed GPU containers with two CPUs, two math threads and a 3 GiB memory cap. See run.sh and results/*.log. The public smoke passed with the installed solution. The two suites share the physical generator and differ in seed only. The unseen seed was drawn after calibration and is recorded for replay. No hidden trial was used to train the frozen encoder.
"""]
out.append(f"Development seed 17685. Independent seed {(a/'stress_seed').read_text().strip()}.\n")
out.append("| Run | Reward | Verify s | 600 s / verify | Cgroup peak MiB | CUDA reserved MiB | Max slots | Peak µV |\n|---|---:|---:|---:|---:|---:|---:|---:|")
for name,d in runs.items():
    assert d['elapsed'] < 120 and d['gpu']<2*1024**3 and d['gpu']+d['mem']<3*1024**3
    out.append(f"| {name} | 1.0 | {d['elapsed']:.2f} | {600/d['elapsed']:.1f}× | {d['mem']/2**20:.2f} | {d['gpu']/2**20:.2f} | {d['slots']} | {d['peak']:.4f} |")
out.append("\nThe packet capacity is a hard discrete limit with zero extra slots. All runs passed shape, gradient, finiteness, integration and ±100 µV guards. Cgroup and CUDA allocator peaks are separate observations on unified memory. Even their sum stays under 3 GiB. Paired runs match on every score and packet bit.\n")
for name in ['dev1','unseen1']:out.append(f"* {name[:-1]} SHA-256 `{runs[name]['digest']}`")
out.append("\n## Oracle margins\n\nHeadroom is 100 × (cap − measured) / cap. Worst means the maximum of the 12 independently scored groups for each metric.\n\n| Scope | Metric | Cap | Dev | Margin | Unseen | Margin |\n|---|---|---:|---:|---:|---:|---:|")
for key,cs in limits.items():
    for j,c in enumerate(cs):
        x,y=[runs[n][key][j] for n in ['dev1','unseen1']]
        out.append(f"| {key} | {axes[j]} | {c} | {x:.7f} | {margin(x,c):.2f}% | {y:.7f} | {margin(y,c):.2f}% |")
        assert 15<=margin(x,c)<=24 and 15<=margin(y,c)<=24
out.append("""
## Mechanical controls

All four required controls failed. Scores below use W / H / R0 / R48. The supplemental feature-priority variant is shown separately. Full-precision rows are in results.

| Control | Reward | Pooled | Per-axis group failures | Groups failing any |
|---|---:|---|---|---:|""")
for name,d in controls.items():
    if 'groups' in d:
        out.append(f"| {name} | 0.0 | {fmt(d['pooled'])} | {' / '.join(map(str,d['fails']))} | {sum(bool(row) for row in misses(d))} |")
    else:out.append(f"| {name} | 0.0 | Missing integrated receiver | — | — |")
out.append("""
The untouched starter and separate DCT transmitter fail on the receiver call. The integrated static control weights spectral energy and records features without using them for allocation. The strong control differentiates both client views, computes the exact diagonal of the Gauss–Newton metric including the DFT band term, and performs five progressive pruning stages with warm-started strong-Wolfe L-BFGS and per-row best retention. It uses a physical penalty of 0.36. The supplemental run (tuned.log, feature_priority.sh) uses 0.18. Earlier pilots with higher physical weights exposed insufficient discrimination under the first limits. The final reference carries compensated values into refinement and targets smaller feature errors. No model trial is implied by these numerical controls.

| Phantom | Dev oracle | Independent oracle | Strong control | Failed caps |
|---|---|---|---|---|""")
labels=['Mu desynchronization','Beta rebound','Task theta','Alpha blocking','Slow wave','Spindle burst','Blink','Muscle burst','Contact transient','Evoked complex','Harmonic drive','Mixed activity']
for i,label in enumerate(labels):
    out.append('| '+' | '.join([label]+[fmt(d['groups'][i]) for d in [runs['dev1'],runs['unseen1'],strong]]+[misses(strong)[i] or '—'])+' |')
(a/'A-REPORT.md').write_text('\n'.join(out)+'\n')
seed=json.loads((a/'seed_spec.json').read_text())
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=True,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['overlapping single-electrode EEG tokenization','frozen local and global attention with differentiable CUDA inference','rate-constrained waveform and fast-band preservation across two receiver alignments'],wrong_controls_failed=4,strong_baseline_failed_regimes=failed)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
