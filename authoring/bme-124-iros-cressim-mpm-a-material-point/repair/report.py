from pathlib import Path
import json,re
here=Path(__file__).resolve().parent
a=here.parent
gates={'Mean':[.01405,.00205,.000955,.00121,.00271,.0072],'Maximum':[.0256,.00575,.00270,.00378,.00685,.01375]}
names=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','strong_b','oracle1','oracle2']
out=['''# Role A repair and verification

## Root cause and intervention

The original frozen blind control passed 13/13 in an independent Docker reproduction (reproduced.json). Its 32 markers and 0.00015 mm/ms noise were outside the repaired acquisition envelope. The old blind files remain in frozen-b. The official task tests now use the preserved development acquisitions and the blind verifier with family labels reflecting the six calibration mass pairs. The second suite uses independent seeds and the Role B forward implementation. Neither the six scoring rules, their twelve limits, the engine nor the reference estimator changed. The old blind cases are unsuitable for the new protocol and will still pass the old control.

The contract fixes absolute noise, duration and marker design, independent gaps, delay, drift, registration, pickup, load ranking, outlier frequency and signal gain. It also specifies clock edges, no padding, stencil and geometry ties. The one-point smoke remains the only public sample. PUBLIC-HANDOFF.md records the audit. No frontier model trial was run.

## System and checks

See PROVENANCE.md for the read-only source mapping and upstream corrections. The fixed host executes quadratic 3-D scatter and gather, arc and polyline distance queries, affine transfer, advection and finite strain updates. The editable stress law carries separate fading memory per particle. The contact operator couples shared nodes to both finite-inertia instruments. The independent observer checks impulse balance and the final relative-velocity law during every rollout. The reference reduces the coupled solve to twelve rigid degrees of freedom and fits ten parameters with full forward differences, two clock searches, nuisance regression and vector reweighting. The midpoint replay checks the forward path separately. The prescribed-twist control omits reaction feedback. The bypass builds and runs a separate predictor while leaving the collected host untouched. Both fail at the nominal check, as does the starter.

The original strong control uses the full physics with scalar Huber residuals. strong_b is a byte-identical copy of the blind stress, contact and identification sources, including the profiled componentwise Huber fit with both clock searches and damped bounded Gauss–Newton. Each uses only the supplied calibration record. The two implementations are tested separately.

## Acquisition qualification

Sensor sigma alone cannot bound inverse conditioning. An unstratified new-seed pilot exceeded tissue and deformation limits (repair/pilot/pilot.log). A subsequent pilot exposed incorrect lag indexing in the private uncertainty calculation. The corrected code uses the regime index modulo twelve before choosing delays. All twelve pilot calibration IDs from that selection were excluded from the final candidate set. No pilot result counts toward acceptance.

The stress suite is an independently seeded, deliberately stratified engineering stress test. It is not an IID estimate of success on arbitrary phantom draws. Before either graded solver ran on these cases, repair/qualify.py propagated sensor errors locally using known truth, correct clocks, independent forward differences, vector-weighted drift and registration removal and four local updates. This private design model shares the oracle’s vector reliability assumption. It does not run identify or read oracle or control scores. Alternate replay rigs vary mass, inertia, excitation, span angle and marker placement. A binary feasibility problem selects one acquisition per design stratum with propagated mean and maximum errors near 80% of the published limits. See repair/design.log and repair/stress.sha256. No case adjustment followed the final freeze. This procedure controls physical observability as well as sensor severity. A blind regeneration should independently qualify the acquisition design before freezing, without any graded solver feedback. Other distributions can have different margins.

## Docker evidence

ARM64 CPU image '''+ (a/'image.log').read_text().strip()+'''. Offline build and fresh removed containers with two CPUs and 2800 MiB memory limit. Zero GPU use. Elapsed verification includes static compilation. Peak memory is cgroup memory.peak. Rows include twelve specimens and the pooled check. IDs in the last column fail at least two individual limits. Missing quantitative results imply a failed nominal check.

| Suite | Implementation | Reward | Passed / 13 | Failed specimens | Seconds | Peak MiB | Multiple violations |
|---|---|---:|---:|---:|---:|---:|---|''']
rows={}
times=[]
for suite in ('dev','stress'):
    for name in names:
        base=here/(suite+'-results')/name
        r=json.loads(base.with_suffix('.json').read_text())
        log=base.with_suffix('.log').read_text()
        def field(k):return float(re.search(k+r' ([\d.]+)',log)[1])
        sec=field('elapsed_ns')/1e9
        reward=field('reward')
        assert reward==float(name.startswith('oracle'))==float(r['counts']['pass']==13)
        cases=r['cases']
        rows[suite,name]=cases
        ids=[str(c['id']) for c in cases[:-1] if len(c.get('failed',[]))>=2]
        if name.startswith('strong'):assert len(ids)>=4 and len(cases[-1]['failed'])==6
        if reward:times.append(sec)
        out.append(f"| {suite} | {name} | {reward} | {r['counts']['pass']} | {sum(not c['pass'] for c in cases[:-1])} | {sec:.3f} | {field('peak_bytes')/2**20:.2f} | {', '.join(ids) or '—'} |")
    assert rows[suite,'oracle1']==rows[suite,'oracle2']
out.append(f'''
The 600 s timeout is {600/max(times):.2f} times the slowest reference run. All case outputs recorded by the grader agree exactly between the two runs of each suite. The affine regression and byte-identical development fixture regeneration passed again in repair/fixture-check.log. The original and repaired blind verification reports are separate.

## Quantitative gates

Margins are 100 × (1 − error / ceiling). Maximum refers to the worst of twelve individually constrained errors. Strong columns show errors in the same units.

| Suite | Gate | Axis | Ceiling | Oracle | Margin | Original strong | Blind strong |
|---|---|---|---:|---:|---:|---:|---:|''')
for suite in ['dev','stress']:
    for gate,limits in gates.items():
        for axis,limit in zip(rows[suite,'oracle1'][0]['scores'],limits):
            def score(name):
                c=rows[suite,name]
                return c[-1]['scores'][axis] if gate=='Mean' else max(i['scores'][axis] for i in c[:-1])
            x=score('oracle1')
            margin=100*(1-x/limit)
            assert 15<=margin<=24
            out.append(f"| {suite} | {gate} | {axis} | {limit} | {x:.10g} | {margin:.4f}% | {score('strong_competent_baseline'):.10g} | {score('strong_b'):.10g} |")
out.append('''
## Discrete and safety gates

All require zero violations. The oracle produced ten finite in-box values for each specimen. Contact residual, inactive impulse, finite output, stream shape and grid checks passed throughout. Determinant bounds are [0.65,1.45] in replay. A zero nominal tolerance ratio means exact component agreement at driver precision.

| Suite | Nominal passes | Maximum ratio | Safe transfers | Min J | Max J | Pooled passes |
|---|---:|---:|---:|---:|---:|---:|''')
for suite in ['dev','stress']:
    c=rows[suite,'oracle1'][:-1]
    out.append(f"| {suite} | 12/12 | {max(v['nominal_ratio'] for v in c)} | 12/12 | {min(v['J'][0] for v in c)} | {max(v['J'][1] for v in c)} | 6/6 |")
out.append('''
## Reproduction

From the authoring folder run `bash gate.sh` and `SUITE=stress bash gate.sh`, then `python3 repair/report.py`. Logs and all case scores are under repair/{dev,stress}-results. Run `bash verify-fixtures.sh` while the assigned image exists. Remove the assigned dev image after verification. The old blind hashes resolve by substituting frozen-b for the original task tests folder.

For full regeneration, `bash repair/export.sh` converts preserved dev records. For stress, from repair run the following with the assigned image present. The private independent forward binary is b-controls/refbench. Its SHA-256 is c6b112427a8434a698f88f2753797eba9a2e7b3eb4366d7071a232177a45a63f. The numbered alternate rigs use the calibration ID plus 1200 times the rig number. Compare against the saved manifests before replacing evidence.

```bash
bash pool.sh generate.py 0 192
bash runqual.sh 0 120 clean1.log
bash runqual.sh 120 192 clean2.log
bash rigs.sh
bash extend.sh
bash freeze.sh 192
```

For independent generation use new deterministic seeds, all twelve acquisition strata, and the public sensor model. Keep one specimen per duration and scale combination. Rotate contrasts across regions, vary axial resistance and support overlap, and include both light and heavy tools with independently varied transfer drives. Preserve six distinct mass pairs twice each. Check the physical range, delay and coverage invariants using repair/audit_fixtures.py for this design. Freeze before testing controls or oracle. No guarantee is made for arbitrary random draws or a different physical design.''')
(a/'A-REPORT.md').write_text('\n'.join(out)+'\n')
