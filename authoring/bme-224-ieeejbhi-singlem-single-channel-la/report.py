from pathlib import Path
import json,re
a=Path(__file__).resolve().parent
def read(name):
    s=(a/'results'/'repair'/(name+'.log')).read_text()
    raw=[line for line in s.splitlines() if line.startswith('{"pooled"')]
    def get(pat,cast=str):
        v=re.search(pat,s)
        if v:return cast(v[1])
    return dict(json.loads(raw[0]) if raw else {}, reward=get('reward ([0-9.]+)',float), digest=get('packet digest (\\w+)'), elapsed=get('verify seconds ([0-9.]+)',float), mem=get('cgroup_peak ([0-9]+)',int), gpu=get('reserved peak ([0-9]+)',int), peak=get('decoded peak ([0-9.]+)',float), slots=get('decoded nonzeros ([0-9]+)',int))
axes=['W','H','R0','R48']
limits={'pooled':[.77,1.42,.154,.154],'worst':[1.,1.56,.184,.180]}
runs={n:read(n) for n in ['dev1','dev2','fresh1','fresh2']}
controls={n:read(n) for n in ['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','feature_priority']}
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
for name in ['dev','fresh']:
    for k in ['groups','digest','pooled','worst']:
        assert runs[name+'1'][k]==runs[name+'2'][k]
assert runs['dev1']['digest']!=runs['fresh1']['digest']
for suite,seed in [('dev','17685'),('fresh',(a/'repair-seed').read_text().strip())]:
    for n in (1,2):
        assert (a/'results'/'repair'/f'{suite}{n}.log').read_text().splitlines()[0]=='suite seed '+seed
strong=controls['strong_competent_baseline']
failed=sum(bool(row) for row in misses(strong))
assert sum(len(row.split())>=2 for row in misses(strong))>=4
assert [i for i,m in enumerate(misses(strong)) if 'R0 R48' in m]==[1,7,10,11]
evidence=a/'results'/'repair'
b=json.loads((evidence/'blind1.json').read_text())
assert b['counts']=={'total':33,'pass':33,'fail':0}
assert 'reward 1.0' in (evidence/'blind1.log').read_text()
details={c['name']:c['details'] for c in b['cases']}
edge=details['batch_edge_4_wire_and_hooks']
usage=details['memory_budget_gpu_2gib_total_3gib']
calls=details['pack_192_cuda_receive_and_hooks']
quality=details['pooled_192_metrics']
wire=details['wire_format_192_slots_and_uv_bounds']
boundary=(evidence/'boundary.log').read_text()
assert 'Interface OK' in boundary
pair=json.loads(next(line for line in boundary.splitlines() if line.startswith('{')))
assert pair['max_before']>100>=pair['max_after'] and pair['repaired']>0
assert b['elapsed_sec']<=120 and edge['max_abs_uv']<=100
assert runs['dev1']['digest']==re.search('packet digest (\\w+)', (a/'results/dev1.log').read_text())[1]
assert all('NotImplementedError' in (evidence/(name+'.log')).read_text() for name in ['nop','standalone_bypass'])
assert all('pooled' in controls[name] for name in ['decoupled_or_static','strong_competent_baseline','feature_priority'])
out=["""# Role A verification report

## What is evaluated

The offline transmitter stores at most 164 signed coefficient/index pairs per 464-sample scalp segment. The same 4,100-bit payload must preserve the waveform, 13–50 Hz content and two contextual views offset by 375 ms. Sparse support decisions change overlapping frames and attention across every token. The physical metrics use the trace's ideal real-amplitude sparse projection error as the normalization. W measures excess error and H measures the band residual. R0 and R48 measure the two frozen client outputs in thousandths of a feature unit.

Both editable interfaces are inside the adapted upstream modules. The original frozen CNN, replicated windows, local transformer, bottleneck, global transformer and token projection execute on CUDA. The reference forms both receiver Jacobians, uses a regularized inverse Gram matrix and rank-one elimination with amplitude compensation, then applies batched BFGS on the nonlinear features and physical penalty before integer quantization. This is a benchmark extension of the paper’s channel representation and fast-band preservation problem. It makes no clinical performance claim.

The first 322 lines of the shipped model differ from the pinned encoder only in a docstring. A strict checkpoint load and re-export in Docker reproduced the 3,271,729 float values in the anonymous state file exactly. See check-export.py and results/repair/export.log.

The private A grader checks immutable source prefixes and weights, CUDA forward hooks during both calls, a differentiable two-view probe and packet constraints. Student code runs in a separate process. A fresh independent receiver built from the frozen portions checks the probe and re-encodes both decoded and original traces with the upstream channel extractor. The packet digest covers all int16 rows restored to generation order. Using a separate file without extending the upstream methods fails before scoring.

## Repair and contract audit

The previous packetizer saturated each coefficient to int16 but could still reconstruct 100.498492 µV on a valid input. The final packetizer measures each quantized row with the stipulated float64 inverse DCT. It preserves legal rows byte for byte. For an excess peak p, it multiplies the codes by (100 − √164/256 − 10⁻⁹)/p and rounds once to nearest. Each active coefficient incurs at most 1/256 µV of rounding error. Orthonormal synthesis preserves the error vector's Euclidean norm, at most √164/256 µV. This bounds its largest absolute sample. Scaling cannot activate a zero slot or exceed the int16 range. The small additional allowance covers float64 numerical error.

The published contract and Role B tests remain byte-for-byte as supplied. The full offline input starts at n=0 on a 128 Hz clock. The clients have four 128-sample tokens each, beginning at 0/96/192/288 and 48/144/240/336. Their local five-token contexts replicate boundaries. Each view restarts positions and uses float32 0.01 scaling. No wrap, extra padding or causal prediction enters the calculation. The wire peak applies before feature scaling, including both endpoints. Quantization ties are free, denominator ties count with multiplicity, and equality passes all limits. The rectangular real FFT selects bins 48 through 181 inclusive.

## Execution

The environment uses the authorized ARM64 base and includes the unmodified GPU compose template. Manual Docker runs requested GPUs with --gpus all. The actual checks used network-disabled, automatically removed GPU containers with two CPUs, two math threads and a 3 GiB memory cap. See repair-run.sh and results/repair/. The public smoke passed with the installed solution. The Docker image used the required bmebench-a task tag. The two Role A suites share the physical generator and differ in seed only. The fresh seed was drawn after calibration and is recorded for replay. No hidden trial was used to train the frozen encoder.
"""]
out.append(f"Development seed 17685. Independent seed {(a/'repair-seed').read_text().strip()}.\n")
out.append("| Run | Reward | Verify s | 600 s / verify | Cgroup peak MiB | CUDA reserved MiB | Max slots | Peak µV |\n|---|---:|---:|---:|---:|---:|---:|---:|")
for name,d in runs.items():
    assert d['elapsed'] < 120 and d['gpu']<2*1024**3 and d['gpu']+d['mem']<3*1024**3
    out.append(f"| {name} | 1.0 | {d['elapsed']:.2f} | {600/d['elapsed']:.1f}× | {d['mem']/2**20:.2f} | {d['gpu']/2**20:.2f} | {d['slots']} | {d['peak']:.4f} |")
out.append("\nThe packet capacity is a hard discrete limit with zero extra slots. All runs passed shape, gradient, finiteness, integration and ±100 µV guards. Cgroup and CUDA allocator peaks are separate observations on unified memory. Even their sum stays under 3 GiB. Paired runs match on every score and packet bit.\n")
for name in ['dev1','fresh1']:out.append(f"* {name[:-1]} SHA-256 `{runs[name]['digest']}`")
out.append("\n## Oracle margins\n\nHeadroom is 100 × (cap − measured) / cap. Worst means the maximum of the 12 independently scored groups for each metric.\n\n| Scope | Metric | Cap | Dev | Margin | Unseen | Margin |\n|---|---|---:|---:|---:|---:|---:|")
for key,cs in limits.items():
    for j,c in enumerate(cs):
        x,y=[runs[n][key][j] for n in ['dev1','fresh1']]
        out.append(f"| {key} | {axes[j]} | {c} | {x:.7f} | {margin(x,c):.2f}% | {y:.7f} | {margin(y,c):.2f}% |")
        assert 15<=margin(x,c)<=24 and 15<=margin(y,c)<=24
out.append(f"""
## Independent verifier replay

The existing Role B entry point ran directly in Docker with the repaired solution. All {b['counts']['total']} checks passed, including all 12 groups and the pooled SLA. Reward was 1.0. The verifier took {b['elapsed_sec']:.3f} s ({600/b['elapsed_sec']:.2f}× timeout margin). The edge batch peaked at {edge['max_abs_uv']:.9f} µV with at most {edge['max_nnz']} slots. The quality batch peaked at {wire['max_abs_uv']:.6f} µV with at most {wire['max_nnz']} slots.

The 192-row call took {calls['pack_192_sec']:.3f} s. Hooks counted {calls['receive_cuda_rows']} receiver input rows, {calls['model_fwd_views']} CUDA views, {calls['cnn_cuda_calls']} CNN and {calls['tx_cuda_calls']} global Transformer calls. Maximum absolute forward error was {details['probe_7_forward_match']['max_abs_err']:g} and VJP error was {details['probe_7_vjp_match']['max_abs_err']:.3g}. Peak RSS was {usage['total_rss_mib']:.2f} MiB out of 3072 and peak reserved GPU memory was {usage['gpu_reserved_mib']:.2f} MiB out of 2048.

| Role B axis | Pooled | Margin | Maximum group | Margin |
|---|---:|---:|---:|---:|""")
for key in axes:
    worst=max((row for row in details.values() if 'n_traces' in row),key=lambda row:row['metrics'][key])
    out.append(f"| {key} | {quality['metrics'][key]:.6f} | {quality['headroom_pct'][key]:.2f}% | {worst['metrics'][key]:.6f} | {worst['headroom_pct'][key]:.2f}% |")
out.append(f"""
Role B uses an independently designed clinical generator. Its W and both feature margins exceed the 24% calibration target on the pooled batch. The quality scores agree with the pre-repair report to its displayed precision. The 15–24% calibration check above uses the Role A development and newly drawn suites. The public thresholds, independent fixtures and quality optimizer are unchanged.

## Additional peak regression

The private stress/boundary.py run paired {pair['rows']} traces with and without the final safeguard, including 144 traces reaching exactly 100 µV in magnitude and 48 polarity inversions among those 144. It corrected {pair['repaired']} rows. The other {pair['untouched']} packets were bit-identical. The largest absolute decoded sample fell from {pair['max_before']:.9f} to {pair['max_after']:.9f} µV. No correction introduced a new slot. The maximum count was {pair['peak_slots']}. This is a wire regression separate from the scored quality suites.
""")
out.append("""
## Mechanical controls

All four required controls and the supplemental variant failed on the development suite. Scores below use W / H / R0 / R48. The supplemental feature-priority variant is shown separately. Full-precision rows are in results/repair/.

| Control | Reward | Pooled | Per-axis group failures | Groups failing any |
|---|---:|---|---|---:|""")
for name,d in controls.items():
    if 'groups' in d:
        out.append(f"| {name} | 0.0 | {fmt(d['pooled'])} | {' / '.join(map(str,d['fails']))} | {sum(bool(row) for row in misses(d))} |")
    else:out.append(f"| {name} | 0.0 | Missing integrated receiver | — | — |")
out.append("""
The untouched starter and separate DCT transmitter fail on the receiver call. The integrated static control weights spectral energy and evaluates the receiver without using its features for allocation. The strong control differentiates both client views, computes the exact diagonal of the Gauss–Newton metric including the DFT band term, and performs five progressive pruning stages with warm-started strong-Wolfe L-BFGS and per-row best retention. It uses a physical penalty of 0.36. The supplemental run (feature_priority.log, feature_priority.sh) uses 0.18. All three integrated controls saturate the wire codes and enforce the decoded peak before scoring. The strong control missed both feature ceilings for beta rebound, muscle burst, harmonic drive and mixed activity. All four quality ceilings failed for muscle burst. The score reflects numerical quality after a valid decode. These tests do not measure frontier-agent performance.

| Phantom | Dev oracle | Independent oracle | Strong control | Failed caps |
|---|---|---|---|---|""")
labels=['Mu desynchronization','Beta rebound','Task theta','Alpha blocking','Slow wave','Spindle burst','Blink','Muscle burst','Contact transient','Evoked complex','Harmonic drive','Mixed activity']
for i,label in enumerate(labels):
    out.append('| '+' | '.join([label]+[fmt(d['groups'][i]) for d in [runs['dev1'],runs['fresh1'],strong]]+[misses(strong)[i] or '—'])+' |')
(a/'A-REPORT.md').write_text('\n'.join(out)+'\n')
seed=json.loads((a/'seed_spec.json').read_text())
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=True,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['overlapping single-electrode EEG tokenization','frozen local and global attention with differentiable CUDA inference','rate-constrained waveform and fast-band preservation across two receiver alignments'],wrong_controls_failed=len(controls),strong_baseline_failed_regimes=failed,oracle_checks_passed=b['counts']['pass'],decoded_edge_peak_uv=edge['max_abs_uv'],fresh_seed=int((a/'repair-seed').read_text()),repeatable=True)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
