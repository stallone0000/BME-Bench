from pathlib import Path
import ast, json, hashlib, re, os
root=Path(__file__).resolve().parent
os.chdir(root)
a=root.parent
t=a.parents[1]/'tasks'/a.name
spec=json.loads((a/'seed_spec.json').read_text())
def read(name):
    return json.loads(Path(name+'.json').read_text())
def thresholds(src):
    return [ast.literal_eval(x.value) for x in ast.parse(src).body if isinstance(x,ast.Assign) and x.targets[0].id.startswith('THRESH_')]
def mem(name):
    return int(Path(name+'.mem').read_text().splitlines()[-1])/2**20
for line in Path('final.sha256').read_text().splitlines():
    digest,name=line.split()
    assert hashlib.sha256((t/name).read_bytes()).hexdigest()==digest
g=(t/'tests/grade.py').read_text()
P,R=thresholds(g)
old=Path('grade-before.py').read_text()
def omit_thresholds(s):
    return re.sub(r"^THRESH_(POOLED|REGIME) = \{[^}]*\}", "", s, flags=re.M)
assert omit_thresholds(old)==omit_thresholds(g)
assert Path("before-local.sha256").read_bytes()==Path("final.sha256").read_bytes()
assert Path("freeze.sha256").read_text().splitlines()[:3]==Path("final.sha256").read_text().splitlines()[:3]
for k in P:
    assert f'| {P[k]} | {R[k]} |' in (t/'environment/CONTRACT.md').read_text()
titles={'final':'Role B development','fresh':'First stress','unseen':'Second stress','release':'Final holdout'}
for name in titles:
    d1,d2=read(name+'1'),read(name+'2')
    assert d1['counts']==d2['counts']==dict(total=82,**{'pass':82,'fail':0})
    for key in ('regimes','pooled'):
        assert d1['summary'][key]==d2['summary'][key]
    assert d1['reward']==d2['reward']==1.
    for n in (name+'1',name+'2'):
        assert mem(n)<=3072 and read(n)['elapsed_sec']<=120
assert read('final1')['summary']['regimes']==read('joint_trial')['summary']['regimes']
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','recovered_scalar','warm_huber','group_huber']
def control(c):
    return c if c in ('warm_huber','group_huber') else 'final_'+c
def failures(v):
    return [k for k in P if v[k]>R[k]]
def multi(r):
    return [n[:3] for n,v in r['summary']['regimes'].items() if len(failures(v))>=2]
strong=read('final_strong_competent_baseline')
assert len(multi(strong))>=4
out=[]
say=out.append
say('''# Mixed EEG and MEG telemetry repair

## Execution and scope

The paper and pinned source map are in PROVENANCE.md. The 256 Hz, two-second phantom varies the geometry and orientation of 16 sources and 64 sensors. Scalp potentials, axial differences and magnetic responses are type centered. Sixteen sensors are absent. Delayed acquisition, unknown sample-wise type references, erasures and contact faults affect the observed channels. The task measures synthetic reconstruction and coding quality. It makes no patient-level claims.

The worker assembles just the two methods into the frozen modules and runs as nobody. The calibrated two-head ForwardSolution supplies L through device.field. BackWardSolution.recover implements the physical inverse in the upstream class. The untrained backward attention projections are unused. RVQ.pack starts and finishes with the real residual encoder and the independent receiver decodes the words with the installed codebooks. The grader directly computes the waveform, periodic Hamming magnitude and first-difference losses. The separate Docker checks verified numerical agreement with losses.py, the signed attention map, spectral support and bit ordering.

## Repairs

* The inverse starts from reference-centered block second differences. After two continuous variance updates it integrates clean and faulted block likelihoods over zero and 0.5 through 2.0. A whitened cosine basis preserves zero-power bins. Weighted projection removes references at each sample. The adjoint accumulates clamped delays even across erasures. Frequency-specific spatial Gram blocks precondition the masked solve.
* The encoder solves a global multiple-choice knapsack with source field energy and temporal costs. It reprices all depths twice using cross-source and interpacket errors. For each fixed allocation, a triangular lattice search keeps up to 32 paths. It reevaluates them against absolute field and adjacent-difference errors, including the current code as an option. Alternating time parity avoids simultaneous changes to both ends of one edge. The global allocation is exact for each cost table. The overall discrete search is approximate.
* The original oracle missed three heavy-fault checks. On the identical six recordings, source RMS changed from 0.15727 to 0.04839, missing-field RMS from 0.14447 to 0.04154 and decoded field MAE from 0.18763 to 0.13950. The repaired oracle passed the original limits before calibration. The recovered scalar control also passed them, with pooled field MAE 0.16786 and difference MAE 0.21644. These comparisons are recorded in joint_trial.json and scalar_trial.json.
* The original missing-field limits gave the repaired inverse 33.0% pooled and 36.4% worst-regime headroom. The final contract tightens both reconstruction limits and the spectral and temporal limits. Both field MAE limits remain unchanged. The contract also states the existing worker time, memory and repeat tolerances. Only threshold constants changed in the independent grader. The generator, physical scales, sample counts, test families, reduction, worker and mandatory checks are unchanged. See grade-before.py and contract-before.md in repair/.

## Verification

The authorized ARM64 image was built with the task-specific dev tag. Manual runs used two CPUs, a 3 GiB cgroup limit, no network or GPU, and two threads for OpenBLAS, OpenMP, MKL and Torch. The fixture and solver need no learned checkpoints. The 600-second Harbor timeout includes startup. The table reports verifier elapsed seconds and whole-container cgroup peaks. Every pair matched exactly across all 65 regime and five pooled values.

Development uses base 217000. Exploratory validation used 38240121. The solver hashes in freeze.sha256 were recorded before drawing the first stress base 307394561. Both runs passed. The preliminary worst-regime margins of 15.17% and 25.05% on the two reconstruction axes prompted recalibration. 

The second stress base 106417880 passed twice. The local absent-field constraint had 26.13% headroom on that set, with a binding pooled margin of 23.13%. I tested a 0.076 local limit. It left only 13.44% margin on the next independent draw. I therefore restored the prior 0.0785 value and reran the holdout twice. The result is byte-identical to the task frozen before either of these last two draws (before-local.sha256 and final.sha256). This is a solver holdout. The results informed the choice between limits. All stress margins below use the shipped thresholds. The solver was never adjusted using these draws. 

The private run.sh substitutes only the seed base, including the probe and edge offsets. Each scored suite uses 13 regimes of six recordings each. No recording is dropped.''')
say(f"\nThe independent final holdout base is {Path('confirm.seed').read_text().strip()}.")
say('\n| Run | Checks | Reward | Seconds | Timeout ratio | Worker MiB | Cgroup MiB |\n|---|---:|---:|---:|---:|---:|---:|')
for base,label in titles.items():
    for i in '12':
        n=base+i
        r=read(n)
        sec=r['elapsed_sec']
        say(f"| {label} {i} | 82/82 | 1.0 | {sec:.3f} | {600/sec:.1f}× | {r['summary']['worker_peak_rss_mib']:.1f} | {mem(n):.1f} |")
say('''
## Error margins

Headroom is 100 times one minus the unrounded error divided by its ceiling. Each local entry is the maximum over the 13 means, each of which uses six recordings. The smaller of the pooled and local percentages is binding for that axis.

| Suite | Error | Pool limit | Mean | Margin | Local limit | Worst | Error | Margin |
|---|---|---:|---:|---:|---:|---|---:|---:|''')
for name,label in titles.items():
    s=read(name+'1')['summary']
    for k in P:
        v=s['pooled'][k]
        w,j=max((vals[k],n[:3]) for n,vals in s['regimes'].items())
        assert .15 <= min(1-v/P[k],1-w/R[k]) <= .24
        assert max(1-v/P[k],1-w/R[k]) <= .28
        if name in ('final','release'):
            assert .15<=1-v/P[k]<=.24 and .15<=1-w/R[k]<=.24
        say(f'| {label} | {k} | {P[k]} | {v:.6f} | {1-v/P[k]:.2%} | {R[k]} | {j} | {w:.6f} | {1-w/R[k]:.2%} |')
say('''
## Hard checks

| Requirement | Development | Final holdout |
|---|---:|---:|
| Frozen code, assembly and execution | 4/4 | 4/4 |
| Shape, finite currents, absolute peak at most 10, prefix legality and budget | Pass | Pass |
| Unchanged inputs, silence and deterministic isolation | Pass | Pass |
| Unscored edge probes | 3/3 | 3/3 |
| Pooled plus local comparisons | 70/70 | 70/70 |
| Worker RSS at most 3072 MiB | Pass | Pass |

The packet ceiling is exact. There is no credit for unspent bytes. The independent checks in repair/checks.log covered 1024, 1104, 1180 and 1206 optional bytes at capacity and rejected nine malformed outputs. The public smoke returned (16, 32) and (16, 4, 4) before and after solving.

## Mechanical controls

All controls ran with the same scoring code as the final oracle. The unmodified and standalone controls yield identical scores because the worker ignores the standalone file. The static control uses type-centered ridge per delivered mask. The strong control uses the full delayed inverse, spectral prior, reference projection, sample Huber IRLS and exact field-energy and slope weighted prefix knapsack. The warm version adds robust initialization and spatial block preconditioning. The group Huber control uses the joint oracle codec. The recovered scalar control keeps the oracle inverse and exact scalar knapsack to isolate encoder quality.

| Control | Reward | Passed | Failed | Multi-axis regimes | RMS Z | RMS H | MAE P | MAE F | MAE Δ | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|''')
for c in controls:
    r=read(control(c))
    assert r['reward']==0 and r['counts']['total']==82 and mem(control(c))<=3072
    assert r['families']['interface_hard_limits_and_purity']['fail']==0
    s=r['summary']
    issues=sum(len(failures(v)) for v in s['regimes'].values())
    assert issues+sum(s['pooled'][k]>P[k] for k in P)==r['counts']['fail']
    vals=' | '.join(f'{s["pooled"][k]:.6f}' for k in P)
    say(f"| {c} | 0.0 | {r['counts']['pass']} | {r['counts']['fail']} | {len(multi(r))} | {vals} | {r['elapsed_sec']:.3f} |")
say(f"\nThe strong control exceeded two or more limits in {len(multi(strong))} regimes ({', '.join(multi(strong))}). The recovered scalar control failed the pooled difference limit and the local difference limit in " + ', '.join(n[:3] for n,v in read(control('recovered_scalar'))['summary']['regimes'].items() if v['mae_d']>R['mae_d']) + '.')
say('''
## Reproduction and audit

Use repair/run.sh NAME for development, repair/run.sh NAME oracle 617804756 for the holdout and repair/run.sh NAME CONTROL for each directory in a-controls/. The final logs use final1, final2, release1, release2 and final_CONTROL, except warm_huber and group_huber which use the control name alone. Private artifacts stay outside the task. The only public smoke test checks shape. PUBLIC-HANDOFF.md records all 11 visible file digests. The complete task scan includes the hidden worker, verifier and solution. Both original license notices remain intact.''')
harbor=list(Path('harbor').glob('sql-217-release/*/verifier/results.json'))
assert len(harbor)==1
h=json.loads(harbor[0].read_text())
assert h['reward']==1 and h['counts']['pass']==82 and h['summary']['regimes']==read('final1')['summary']['regimes']
assert h['elapsed_sec']<=120 and h['summary']['worker_peak_rss_mib']<=3072
say(f"\nHarbor 0.28.0 independently ran the oracle through the Docker environment. It earned 1.0 with 82/82 checks in {h['elapsed_sec']:.3f} verifier seconds. The 65 regime results match the direct Docker trials exactly.")
(a/'A-REPORT.md').write_text('\n'.join(out)+'\n')
status=dict(status='ready_for_b',task_id=spec['task_id'],subdomain=spec['subdomain'],stack=spec['stack'],gpu_required=False,repo_url=spec['repo_url'],commit_sha=spec['head_sha'],real_system_mechanisms=['Calibrated mixed EEG and MEG forward attention','Delayed source inversion with reference projection and contact block inference','Four-stage residual quantization with joint spatial and temporal code search','Decoded field, spectral and temporal reconstruction'],wrong_controls_failed=len(controls),strong_baseline_failed_regimes=len(multi(strong)))
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
