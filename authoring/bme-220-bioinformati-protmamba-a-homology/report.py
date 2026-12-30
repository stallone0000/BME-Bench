"""Render the repair audit from final Docker verifier outputs only."""
import ast, json, hashlib
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parent
work = root/'repair'
task = root.parents[1]/'tasks'/root.name
seed = json.loads((root/'seed_spec.json').read_text())
for line in (work/'final.sha256').read_text().splitlines():
    digest,name=line.split('  ')
    assert hashlib.sha256((task/name).read_bytes()).hexdigest()==digest
caps={node.targets[0].id: ast.literal_eval(node.value)
      for node in ast.parse((task/'tests/verify.py').read_text()).body
      if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name)
      and node.targets[0].id in ('FAMILY_CEILINGS','SUITE_CEILINGS','EXCURSION_LIMIT')}
suite=caps['SUITE_CEILINGS']
family=caps['FAMILY_CEILINGS']
axes=list(suite)
contract=(task/'environment/CONTRACT.md').read_text()
rows=[line.split('|') for line in contract.splitlines() if line.startswith('| ')][1:]
assert [(float(r[3]),float(r[4])) for r in rows]==[(suite[k],family[k]) for k in axes]

def read(name,reward):
    folder=work/('final-'+name)
    assert float((folder/'reward.txt').read_text())==reward
    r=json.loads((folder/'results.json').read_text())
    assert r['elapsed_sec']>0 and r['peak_rss_mib']<3072
    r['memory']=int((folder/'peak.bytes').read_text())/2**20
    assert r['memory']<3072
    assert r['elapsed_sec']<120
    r['rows']=[c for c in r['cases'] if c['name'].startswith('F')]
    return r

groups={'b':'Role B','dev':'Dev','fresh':'Stress','holdout':'Holdout'}
controls=['nop','standalone_bypass','decoupled_or_static','dummy_calibrate','forward_beam','strong_competent_baseline']
runs={}
scores={}
worst={}
density={}
for name,label in groups.items():
    pair=[read(name+str(i),1) for i in (1,2)]
    runs[name]=pair
    a,b=pair
    for r in pair:
        assert r['counts']==dict(total=36,**{'pass':36,'fail':0})
        assert len(r['rows'])==12
    assert a['suite']==b['suite']
    for x,y in zip(a['rows'],b['rows']):
        assert x['name']==y['name']
        for k,v in x['metrics'].items():
            if k!='elapsed_sec': assert v==y['metrics'][k]
        if name!='b': assert len(x['metrics']['digest'])==64
    ms=[c['metrics'] for c in a['rows']]
    d=[m['moved_count']/m['N'] for m in ms]
    assert min(d)>=.06 and max(d)<=.15 and .10<=mean(d)<=.12
    density[name]=(min(d),mean(d),max(d))
    scores[name]={k:a['suite'][k]['mean'] for k in axes}
    worst[name]={k:max(m[k] for m in ms) for k in axes+['max_abs']}
    for k in axes:
        assert a['suite'][k]['ceiling']==suite[k]
        assert abs(mean(m[k] for m in ms)-scores[name][k])<1.e-14
    for k,v in scores[name].items():
        assert .18<=1-v/suite[k]<=.24,(name,k,v)
    for k,v in worst[name].items():
        assert .15<=1-v/family.get(k,1.30)<=.24,(name,k,v)
bad={name:read(name,0) for name in controls}
strong=bad['strong_competent_baseline']
def regimes(r,both=False):
    return {x['family'] for x in r['rows'] if not x['passed'] and
            (not both or all(x['metrics'][k]>family[k] for k in ['moved','handoff']))}
assert len(regimes(strong,True))>=4
for r in [strong,bad['forward_beam']]:
    assert all(not r['suite'][k]['passed'] for k in ['moved','handoff'])
    assert all(r['families'][label]['fail']==0 for label in ('integrity','integration_antibypass','boundaries_format','resources'))
assert '21 exact-integer' in (work/'integer.log').read_text()
allruns=sum(runs.values(),[])
sec=max(r['elapsed_sec'] for r in allruns)
rss=max(r['peak_rss_mib'] for r in allruns)
memory=max(r['memory'] for r in allruns)
out=[]
add=out.append
add(f"""# Role A repair verification

All four suites passed 36/36 twice on ARM64 Docker. All six controls earned 0.0. The longest verifier run took {sec:.3f} seconds, giving {600/sec:.1f}× headroom under the 600 s timeout. Maximum process peak RSS was {rss:.2f} MiB. The largest container memory peak was {memory:.2f} MiB. These measurements include the CPU-only numerical replay. No GPU slot, pretrained weights, network access or training were needed. This repair used Docker directly. The earlier Harbor results in B-REPORT.md predate the repair. No frontier agent pass rate was measured.

## Execution path and fixes

The pinned upstream source and paper mapping are in PROVENANCE.md. Each synthetic unaligned family goes through the original tokenizer, SegmentBatch.apply and SpanBatch.split_sequences. The windows preserve row-local residue positions through relocation. PositionBlock concatenates the token and position embeddings used by calibrate. The archive encodes the resulting activation stream. A separate verifier reconstructs the packed coordinates, checks frozen source and live calls, decodes the bytes, then evaluates three input-dependent retention horizons without resetting between chains. Its sign-flip probe caught the dummy calibration call. This is an activation-storage benchmark with a reduced scan and deterministic synthetic projections. It makes no prediction of protein function or clinical performance.

The compiled search separates paths by the number of half-steps spent in the current tile. It retains up to 80 distinct state cells per count, preserves state across tiles and traces back a complete trajectory. At an integral activation only the integer itself enters the search. A backward regularized 3-by-3 Riccati recursion includes upcoming projected readouts and row ends. The forward pass uses the actual discrete loss and a relaxed suffix estimate. The event weights depend on the number of moved samples and handoffs relative to N. A second search reprices all five errors unless they already meet 80% of all suite ceilings. Whole-lane substitutions preserve history. Two workers process independent lanes. The search sees the calibrated arrays and event masks. It has no fixture IDs, cached outputs or inter-family state.

The old oracle on Role B scored moved 0.010547 and handoff 0.007246. The repaired oracle scores {scores['b']['moved']:.8f} and {scores['b']['handoff']:.8f}. It passes the original suite ceilings as well. The new suite limits account for the tradeoff in state errors and the longer appended blocks on the independent generator. The handoff suite ceiling stayed fixed. Its family cap tightened because the previous cap gave over 32% worst-family slack. The moved family cap accounts for long contiguous spans. The state caps preserve a separate per-family check. Only the numeric limits changed in Role B's verifier. Its inputs, score equations, integration probes and tests remain intact.

## Sampling and reproducibility

Density counts appended residues divided by all serialized tokens. F05 and F06 have 1003/14584 and 1045/16384, respectively. These counts from the decoder correct the earlier estimates in B-REPORT.md. The contract spells out the population and leaves every individual row free to have zero through full coverage. The two longest cases, adjacent spans and all tail cases remain in the grader.

The three private draws use an independent generator with 12 profiles varying length, clades, substitutions, gaps, insertions, repeats and ambiguity. It redistributes span lengths and gaps after cleaning. Each seed redraws rows, windows and calibration keys. Dev informed search calibration. Stress was drawn after freezing the oracle and suite limits. Family caps were then finalized and the last holdout seed was drawn after hashing all task files. No seed was rejected. The private fixture modules reuse the independent decoder and add per-family archive digests. Repeated runs match every score and all 36 private archive digests exactly. The Role B verifier also checks byte determinism on interleaved probes.

| Suite | Seed | Density min / mean / max | Verify seconds | Reward | Checks |
|---|---|---|---|---|---|""")
for key,label in groups.items():
    source=(work/key/'seed').read_text().strip() if key!='b' else 'original fixtures'
    d=' / '.join(f'{v:.2%}' for v in density[key])
    times=' / '.join(f"{r['elapsed_sec']:.3f}" for r in runs[key])
    add(f'| {label} | {source} | {d} | {times} | 1.0 twice | 36/36 twice |')

add("""
## Numerical acceptance

Cells give the observed error and headroom, computed as 100 × (1 − observed / ceiling). Each family row takes the largest error over the 12 scored records independently for that axis. Comparisons use full precision.

| Measure | Previous ceiling | Final ceiling | Role B | Dev | Stress | Holdout |
|---|---:|---:|---:|---:|---:|---:|""")
for title,dataset,limits,old in [
    ('Mean',scores,suite,[.0334,.0333,.0352,.01105,.00756]),
    ('Worst',worst,dict(**family,max_abs=1.30),[.0355,.036,.038,.015,.00988,1.30])]:
    for (axis,limit),prev in zip(limits.items(),old):
        cells=[f'{dataset[name][axis]:.8f} ({1-dataset[name][axis]/limit:.2%})' for name in groups]
        add(f'| {title} {axis} | {prev} | {limit} | '+' | '.join(cells)+' |')
add("""
Exact checks are pass/fail. Every oracle run passed 4 frozen-source checks, 6 integration checks, 8 boundary checks, 12 scored records, 5 suite checks and 1 resource check. The archive uses exactly 228 bytes per 32-token tile across 12 lanes. Every lane permits 0 to 4 ordered offsets. Zero padding, nibble order, the integer bounds, byte count and all packed coordinates passed. The private integer regression injected all-integral and mixed signals at lengths 31, 32, 33, 63, 64, 65 and 129 with three strides each. All 21 decodes passed. The public workspace retains one interface smoke case.

## Control discrimination on the unchanged Role B families

| Control | Checks passed | Reward | Fast | Intermediate | Slow | Moved | Handoff | Failed families |
|---|---:|---:|---:|---:|---:|---:|---:|---:|""")
for name,r in bad.items():
    values=' | '.join(f"{r['suite'][k]['mean']:.8f}" if r['suite'] else '—' for k in axes)
    failed=str(sum(not c['passed'] for c in r['rows']))+'/12' if r['rows'] else 'unreached'
    add(f"| {name} | {r['counts']['pass']}/{r['counts']['total']} | 0.0 | {values} | {failed} |")
add("""
The untouched starter and the standalone implementation stop at the required pack entry point. The standalone control first passes its own interface smoke. The static control minimizes pointwise error with up to four local refinements and violates the excursion bound. The dummy control recomputes calibration independently and fails the sign perturbation. The forward beam uses Role B's width 25 kernel, genuine integration, exact refinement counts and weights (1, 1, 1.2, 12, 20). The stronger lookahead control searches five steps, tries three refinement prices and refines single and paired edits with propagated quadratic costs. Both numerical baselines passed all integration, integrity, boundary and memory checks and all three state suite limits.

| Family | Regime | Oracle moved | Oracle handoff | Five-step moved | Five-step handoff | Five-step failed axes |
|---|---|---:|---:|---:|---:|---|""")
for oracle,row in zip(runs['b'][0]['rows'],strong['rows']):
    assert oracle['name']==row['name']
    values=' | '.join(f"{x['metrics'][k]:.8f}" for x in (oracle,row) for k in ['moved','handoff'])
    failed=', '.join(k for k,v in family.items() if row['metrics'][k]>v)
    add(f"| {row['name'][:3]} | {row['family']} | {values} | {failed} |")
both=sum(all(c['metrics'][k]>family[k] for k in ['moved','handoff']) for c in strong['rows'])
add(f"""
The five-step control fails at least one family limit in {len(regimes(strong))} of six regime groups. Both event limits fail together in {both} families across {len(regimes(strong,True))} groups. Distinct failing groups are counted once regardless of the number of cases.

## Reproduction

From the private authoring directory, use `bash build.sh`, then `repair/verify.sh b dev fresh holdout` and `repair/verify.sh {' '.join(controls)}`. Each run uses the prescribed dev tag, automatic removal, two CPUs, four two-thread environment settings, no network and a 3 GiB cgroup ceiling. The private suites can be regenerated from their persisted seeds with `python3 repair/suite.py NAME`. The oracle and controls are already assembled. The assembler is make.sh and the two Role B control adapters are in repair/extra_controls.py.

The final evidence consists of repair/final-*/results.json, reward.txt, peak.bytes and the adjacent logs. The initial private driver confused a control log directory with a test mount. Its launch failed before verification. The corrected driver checks for test.sh and all reported runs completed in fresh containers. Earlier calibration logs are excluded. The immutable task manifest is repair/final.sha256. PUBLIC-HANDOFF.md covers the ten public files. The scan of all 13 files found no provenance or host identifiers. No copied weights, local links or archives are distributed.
""")
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],
    gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],
    real_system_mechanisms=['Unaligned homolog packing and original residue positions',
                            'Concatenated token and local position embeddings',
                            'Low-bit archive replay with three selective state horizons, moved readouts and handoffs'],
    wrong_controls_failed=len(bad),strong_baseline_failed_regimes=len(regimes(strong)),
    strong_baseline_two_axis_failed_regimes=len(regimes(strong,True)),
    strong_baseline_two_axis_failed_families=both,
    docker_oracle_reward=1.0,docker_nop_reward=0.0,oracle_runs=len(allruns),
    checks_per_run=36,max_verify_sec=sec,max_rss_mib=rss,max_container_mib=round(memory,2),
    oracle_suite_headroom_pct={g:{k:round(100*(1-scores[g][k]/suite[k]),2) for k in axes} for g in groups})
(root/'A-REPORT.md').write_text('\n'.join(out))
(root/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
