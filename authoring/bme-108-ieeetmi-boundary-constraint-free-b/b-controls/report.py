from pathlib import Path
import json,datetime
b=Path(__file__).resolve().parent
a=b.parent
task=a.name
def read(p):return json.loads(p.read_text())
D={}
timing={}
for name in ('oracle','nop'):
    trial=next((a.parents[1]/'synth/b-verify-jobs'/(task+'-'+name)).glob('*/verifier'))
    rec=read(trial.parent/'result.json')
    assert rec['exception_info'] is None
    v=rec['verifier']
    timing[name]=(datetime.datetime.fromisoformat(v['finished_at'])-datetime.datetime.fromisoformat(v['started_at'])).total_seconds()
    D[name]=read(trial/'results.json')
    assert float((trial/'reward.txt').read_text())==float(name=='oracle')
for name in ['standalone-bypass','decoupled','strong-competent-baseline']:
    path=b/name/'logs/verifier'
    D[name]=read(path/'results.json')
    assert float((path/'reward.txt').read_text())==float(name.startswith('strong'))
o=D['oracle']
s=D['strong-competent-baseline']
axes=list(o['pooled']['metrics'])
def pooled(d):return list(d['pooled']['metrics'].values())
cap=list(o['pooled']['limits'].values())
def margin(row,k):return 100*(1-row['metrics'][k]/row['limits'][k])
defect=f"Strong classical baseline scored 1.0 with 12/12 cases and 6/6 families passing. Pooled {', '.join(axes)} values for oracle {pooled(o)}, baseline {pooled(s)}, limits {cap}. Only three of four wrong controls failed."
(a/'B-STATUS.json').write_text(json.dumps(dict(status='needs_a_repair',task_id=task,defects=[defect],harbor_oracle_reward=1.0,harbor_nop_reward=0.0,oracle_verify_sec=timing['oracle'],total_hidden_cases=12,wrong_controls_failed=3,strong_baseline_reward=1.0),indent=2)+'\n')
lines=[]
p=lines.append
p(f"""# Independent verification of {task}

**Needs Role A repair.** The full classical control passes every family and pooled limit. It achieves lower pooled errors than the oracle on all five axes. The frozen suite therefore fails the discrimination requirement. These results concern this suite only.

## Blind audit and design

The public manifest matched every supplied digest. Manual and pattern review found no paper, source URL, personal identifier, host, internal path or mirror leak. The Dockerfile inherits root from the authorized arm64 physics-robotics image. The scoring definitions and tie handling were sufficient. The public interface supports valid meshes only, so malformed data checks target candidate output. The CPU task requires no GPU.

I preserved the previous verifier and controls unread in the private prior directory. I wrote and hashed the replacement before running the oracle. The digest list is in b-controls/freeze.sha256. After freeze I checked the local upstream revision a1292889a5e60d22a20ea167c14b4fb212f69b69 and confirmed the tetrahedron assembly and ClosestPoint routines. The fixed engine runs stiffness assembly, spring regularization, sparse equilibrium solves, moving triangle projection and final export. The verifier checks fixed source hashes and rebuilds only from those files and the three allowed submissions.

The independent generator starts from seeds 381200 through 381211. It warps triangulated sphere meshes into asymmetric lobes, rejects volume inconsistencies, removes rigid components from smooth signed contact loads and adds rigid motion to the elastic response. SciPy solves an independently assembled isotropic stiffness matrix. The six shuffled levels include both extrema. Crops exclude a persistent cap and vary by view. Each pair emphasizes a different condition.

| Cases | Family | Stress |
|---|---|---|
| 0–1 | Polar gap | Persistent missing capsule and differing noise |
| 2–3 | Opposed contacts | Opposite signs at distant sites |
| 4–5 | Cluster clutter | 12–14% grouped false returns |
| 6–7 | Incompressible | Poisson ratios 0.490 and 0.489 |
| 8–9 | Sparse view | One 100-point acquisition amid dense views |
| 10–11 | Unequal noise | Two noisy intermediate views, up to 2 mm |

Each phantom counts once. Families have equal weight through case averaging. All per-case limits, invariants and pooled gates are mandatory. Independent checks cover 256 volume-sampled fiducials at three levels, full excursion, true normal offsets, symmetric error gradients, linear percentile interpolation, interior forces, equilibrium and all element determinants and stretches at seven levels. All truth fields passed self-comparison below 1e-10. Empty, malformed, overflow, NaN, underscore and excessive values were rejected.

The verifier runs inside main. Each static binary runs unprivileged in an empty chroot with socket creation blocked, a 2560 MiB address-space cap, a 1 MiB file limit and a 30 second process deadline. Build timeout is 150 seconds. The shell initializes a failing result and cleans temporary files on exit. No network or precomputed predictions are needed. The controls ran offline with a 3 GiB Docker limit outside Harbor. Native Harbor uses the supplied 4096 MiB environment setting.

## Native Harbor 0.28.0

| Agent | Reward | Exceptions | Verify seconds | Timeout multiple |
|---|---:|---:|---:|---:|""")
for k,v in timing.items():p(f"| {k} | {float(k=='oracle')} | 0 | {v:.6f} | {600/v:.2f}× |")
p("""
The trial verifier timestamps include the clean build. Native logs are under synth/b-verify-jobs with the task ID and agent suffix. The runner is b-controls/harbor.sh. Host startup fell back to a cached price map. Grading completed offline.

## Control matrix

| Run | Cases passed | Cases failed | Families failed | Pooled axes failed | Reward |
|---|---:|---:|---:|---:|---:|""")
for k,d in D.items():
    p(f"| {k} | {d['counts']['pass']} | {d['counts']['fail']} | {sum(bool(x['fail']) for x in d['families'].values())} | {len(d['pooled']['failed'])} | {float(d['counts']['pass']==12)} |")
p("""
The standalone executable emits zero fields and is excluded by the clean rebuild. The decoupled control uses robust point-to-plane bulk translation with no varying field. The strong control uses 48 farthest-point Gaussian centers per column, projected nominal-axis forces, six rigid modes, FEM compliance and joint robust point-to-plane least squares with noise weighting and ridge regularization. It uses the published interface throughout. Scripts, source and results are under b-controls. No prior winning round was identified.

## Accuracy and headroom

Margins use 100 × (limit − error) / limit. The minimum is taken over all 12 case-specific comparisons for each axis.

| Axis | Pooled limit | Oracle | Strong | Oracle pooled margin | Minimum case margin | Case |
|---|---:|---:|---:|---:|---:|---:|""")
for k,c,x,y in zip(axes,cap,pooled(o),pooled(s)):
    m,i=min((margin(row,k),row['id']) for row in o['cases'])
    p(f'| {k} | {c} | {x} | {y} | {100*(1-x/c):.2f}% | {m:.2f}% | {i} |')
p("""
## Per-case comparison

Each cell gives oracle / strong / limit. Full precision values are in the respective results.json files.

| ID | Target | Excursion | Normal | Strain | Tail |
|---|---|---|---|---|---|""")
for x,y in zip(o['cases'],s['cases']):
    p('| '+str(x['id'])+' | '+' | '.join(f"{x['metrics'][k]:.7f} / {y['metrics'][k]:.7f} / {x['limits'][k]}" for k in axes)+' |')
p("""
## Repair recommendation

The smooth contacts and accurate views near both extremes suit a fixed Gaussian basis. Tightening pooled limits alone cannot separate these runs while preserving the current oracle. Revisit the declared contact variability and acquisition design with an oracle that can handle those variations. Validate against this control and a fresh independent suite before promotion.""")
(a/'B-REPORT.md').write_text('\n'.join(lines)+'\n')
