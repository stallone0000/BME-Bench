"""Check the recorded Docker and Harbor trials before writing the handoff."""
import ast, json, re
from pathlib import Path

a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
r=a/'repair'
seed=json.loads((a/'seed_spec.json').read_text())
workload=(t/'tests/workload.py').read_text()
limits={lock:ast.literal_eval(re.search(lock.upper()+r'_CEILINGS = (\{.*?\})',workload,re.S).group(1)) for lock in ('pooled','peak')}

def read(name,reward):
    s=(r/(name+'.log')).read_text()
    hdr,body=s.split('{',1)
    score,peak=hdr.splitlines()[-2:]
    assert float(score)==reward and 0<int(peak)<3*2**30
    d=json.loads('{'+body)
    assert (d['counts']['fail']==0)==bool(reward)
    d['memory']=int(peak)
    return d

def harbor(agent,expected):
    path=next((r/'jobs'/('sql-281-'+agent)).glob('*/result.json'))
    trial=json.loads(path.read_text())
    assert trial['exception_info'] is None and trial['verifier_result']['rewards']['reward']==expected
    return json.loads((path.parent/'verifier/results.json').read_text())

def stats(d):
    return [c['metrics'] for c in d['cases'] if 'metrics' in c],d['summary']['per_regime']

frozen=read('frozen',1)
h=harbor('oracle',1)
nop=harbor('nop',0)
assert h['counts']['pass']==54 and stats(h)==stats(frozen)
suites=['dev','fresh','stress','holdout']
runs={s:[read(f'oracle-{s}-{i}',1) for i in (1,2)] for s in suites}
assert stats(runs['dev'][0])==stats(h)
for first,second in runs.values():
    assert len(stats(first)[0])==36 and stats(first)==stats(second)
    assert first['counts']['pass']==second['counts']['pass']==54
margins={s:[] for s in suites}
out=['''# Role A repair verification

## What changed

The unchanged Role B verifier passed 54/54 with reward 1.0 after the repair (repair/frozen.log). On R08, fraction MAE fell from 0.010780 to 0.000644 and diffusivity MAE from 0.028469 to 0.004953. Gain MAE fell to 0.000432 on R03, 0.000484 on R04 and 0.000623 on R12. The original limits gave 37.22% to 80.28% clearance. After the original run we tightened all twelve ceilings in the contract and the two matching dictionaries in tests/workload.py. No changes to cases, physics, seeds, aggregation or verifier logic. The earlier Role B report describes the prior version. New limits require independent review.

Both tissue updates now use the full inclusive domain, with a separate denominator safeguard at zero perfusion. A local median pilot downweights isolated spikes without restricting the amplitude of a coherent shift. For each shot we profile the interval coefficient jointly with intercept and slope by eliminating the affine columns. The search uses prefix sums on an eight-voxel mesh at full scale, then refines both edges at single-voxel resolution. The loss compares residuals with and without the predicted signal times the offset, including the squared signal factor. Tied complementary intervals favor the shorter support. Robust refits center affine coefficients over phases after localization. The thermal threshold controls detection, with no amplitude cap on the step. Only a numerical diagonal of 1e-10 stabilizes the affine solve.

The solver alternates these fields with continuous adjacent-knot fitting over all substrates, common anatomy selection and robust shared tissue updates. It refreshes the tissue-subtracted data before estimating flow from a periodic leave-one-phase-out posterior. The result is a simplex over knots with constant network marginal. Noise suppression competes with preserving branching changes, predicting unseen encodings and separating spatial gain from tissue and perfusion.

## Execution evidence

Every verification rebuilds 15 synthetic 3D microvascular graphs at 12 flow levels via the hash-checked 13,895-byte simulator prefix. The modified pressure-resistance relation, conservation solve, segment speeds, volume-stratified seeding, flow-weighted branch selection and translated periodic outlets generate 384-spin walks. The worker encodes all 15,120 signals. Its verified bank feeds the inverse method. Each of 36 acquisitions has 512 voxels, 8 phases and 78 shots. The trusted process separately computes the targets and unrounded losses. PROVENANCE.md maps the research source. These phantoms provide no clinical validation.

A separate Docker comparison against 15 stored upstream graph solutions gives maximum flow discrepancy 3.98e-17 mm³/s and speed discrepancy 1.42e-12 mm/s or smaller (repair/compare.log). Noiseless regression probes with affine drift up to ±0.16 before centering and ±0.24 steps of width 14–41, including both endpoints, give maximum gain error below 4.2e-13. The high-b fit recovers both endpoints of the tissue box to within 5.4e-11 (repair/probe.log).

## Continuous checks

Headroom equals 100 × (1 − MAE / ceiling). Peak is the largest of twelve three-acquisition regime means, independently per metric. Dev uses Role B's original draws. Fresh redraws every acquisition and shuffles call order. Stress also redraws the spin trajectories. An extra per-phase ablation passed the interim peak ΔC limit of 0.546 with 0.537615. We tightened that limit to 0.536 to require better temporal accuracy, reran the entire suite and added Holdout with new acquisition seeds after final freeze. All suites keep the graph geometry and gradient protocol fixed. These are unseen random draws within the specified phantom distribution. The two repeated runs per suite match exactly on all acquisition metrics and regime means.

| Lock | Quantity | Ceiling | Dev MAE | Margin | Fresh MAE | Margin | Stress MAE | Margin | Holdout MAE | Margin |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|''']
for lock,values in limits.items():
    for k,lim in values.items():
        row=f'| {lock} | {k} | {lim:g} |'
        for s in suites:
            v=runs[s][0]['summary'][lock][k]
            margin=100*(1-v/lim)
            margins[s].append(margin)
            row+=f' {v:.9g} | {margin:.2f}% |'
        out.append(row)
print({s:(min(m),max(m)) for s,m in margins.items()})
out.append('''
## Discrete gates, resources and repetitions

Docker ran offline with the authorized ARM64 base, two CPUs, thread limits of two and a 3 GiB cgroup. Each full run checked the simulator prefix, readability, single import, entire bank, endpoint waveforms, all 36 acquisitions, 12 continuous gates and memory. Acquisition checks include finite output shapes, physical box bounds, simplex closure and phase-invariant anatomical mass (both tolerances 1e-6). Encoding tolerance is 1e-7. The worker received read-only arrays as nobody.

| Suite | Checks per run | Reward each | Max bank error | Max endpoint error | Verify seconds | Max container GiB |
|---|---:|---:|---:|---:|---|---:|''')
for s,trial in runs.items():
    d=trial[0]
    edge=next(c['detail'] for c in d['cases'] if c['id'].startswith('encode_edge'))
    times=' / '.join(str(u['summary']['total_verify_sec']) for u in trial)
    out.append(f"| {s} | 54/54 | 1.0 | {d['summary']['max_encode_abs_err']:.3g} | {edge.split('=')[1].split()[0]} | {times} | {max(u['memory'] for u in trial)/2**30:.4f} |")
verify=max([u['summary']['total_verify_sec'] for trial in runs.values() for u in trial]+[h['summary']['total_verify_sec']])
assert verify<=120
out.append(f"""
Harbor 0.28.0 ran both agents with forced builds in the main container. Oracle scored 1.0 (54/54 in {h['summary']['total_verify_sec']} s of verification), nop scored 0.0 ({nop['counts']['pass']}/{nop['counts']['total']}). Neither trial recorded a Harbor exception. The original worker may log a broken pipe on early exit after the starter raises NotImplementedError. The verifier records the failed encode check first. The longest final oracle verification was {verify:g} s, giving {600/verify:.2f}× timeout headroom.

## Controls

The standalone control installs the complete solver in a separate module and leaves the upstream extension untouched. The static control combines high-b tissue fitting with a single flow estimate from temporal medians. The strong solver uses robust local linear spatial regression with Gaussian kernels and boundary correction, joint iterative tissue updates, continuous profile search and the same periodic inference as the oracle. It retains the full parameter range. The extra per-phase ablation keeps the repaired joint gain fit and fixed network, then returns per-phase flow likelihood maximizers without periodic refinement.

| Private control | Checks passed | Reward | Failed gates |
|---|---:|---:|---|""")
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','per_phase_ml']
docs={}
for name in controls:
    d=docs[name]=read(name,0)
    failed=', '.join(c['id'] for c in d['cases'] if not c['passed'])
    counts=d['counts']
    out.append(f"| {name} | {counts['pass']}/{counts['total']} | 0.0 | {failed} |")
out.append('''
| Scored control | f | d | U | ΔC | R | Gain |
|---|---:|---:|---:|---:|---:|---:|''')
for name in controls[2:]:
    for lock in limits:
        vals=' | '.join(f"{docs[name]['summary'][lock][k]:.8g}" for k in limits[lock])
        out.append(f'| {name} {lock} | {vals} |')
out.append('''
| Regime | Strong baseline metrics exceeding peak |
|---|---|''')
fail=0
for name,values in docs[controls[3]]['summary']['per_regime'].items():
    bad=[k for k,lim in limits['peak'].items() if values[k]>lim]
    fail+=len(bad)>=2
    out.append(f"| {name} | {', '.join(bad) or 'none'} |")
assert fail>=4
out.append(f"""
The strong baseline exceeds at least two peak ceilings in {fail} regimes. The per-phase ablation misses only the peak branching-change ceiling, a narrower distinction than the primary control. No claim is made about every possible solver or random draw.

## Audit and replay

The contract specifies spatial and cardiac endpoints, no spatial wrap, cyclic differences through the last bin, full acquisition access, sampling including both gradient endpoints, coordinate translation, column mapping, interpolation and units, inclusive bounds, tie treatment and unrounded aggregation. One miniature smoke fixture remains. The simulator prefix and all public files except CONTRACT.md retain their prior hashes. The only change to Role B tests is stricter constants.

Use the prescribed dev tag to build environment, then run ./recheck.sh and ./run.sh oracle with dev, fresh, stress or holdout as its second argument. Private logs under repair/ include reward, cgroup memory peak in bytes and full JSON. The two private seed variants fresh and holdout replace only acquisition and schedule seeds. Stress additionally replaces walk seeds. The frozen manifest covers solution, tests, contract, controls and seed variants. Native trial results are under repair/jobs/. The interim directory records the earlier ceiling experiment. Logs outside repair/ predate this repair.""")
assert all(15<=min(m) and max(m)<=24 for m in margins.values())
assert min(margins['holdout'])>=18
(a/'A-REPORT.md').write_text('\n'.join(out)+'\n')
status=dict(status='ready_for_b',task_id=a.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,
            repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=[
                'Modified capillary resistance and network pressure balance',
                'Volume-seeded spin transport with flow-weighted branching and periodic outlet translation',
                'Directional diffusion-gradient phase accumulation',
                'Joint gated perfusion, tissue diffusion and receiver motion estimation'],
            wrong_controls_failed=len(controls),strong_baseline_failed_regimes=fail,
            harbor_oracle_reward=1.0,harbor_nop_reward=0.0,total_hidden_cases=54,
            oracle_verify_sec=h['summary']['total_verify_sec'],max_oracle_verify_sec=verify,
            headroom_percent={k:[round(min(v),3),round(max(v),3)] for k,v in margins.items()})
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
