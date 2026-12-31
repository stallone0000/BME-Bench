from results import *
import json,hashlib
def read(f): return (root/f).read_text()
seed = json.loads(read('seed_spec.json'))
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
for c in controls: assert read(c+'.log').rstrip().endswith('0.0')
false = counts(controls[-1])
n_bad = sum(k!='pooled' and len(m)>=2 for k,m in false.items())
assert n_bad>=4 and len(false['pooled'])>=2
for run in ['dev1','blind1']:
    for j,u in enumerate(stats(run)[0]):
        assert .15<=1-u/limits[0][j]<=.24
        k,v,lim=binding(run,j)
        assert .15<=1-v/lim<=.24
assert len(read('check.log').splitlines())==4
assert read('smoke.log').splitlines()==['interface OK']*2
doc=[]
def add(*lines): doc.extend(lines)
add('# Role A verification','', '## Scope and integration','',
'This CPU task extends the paper’s independent multi-document evidence synthesis stage. The official pipeline supports this stage directly from exported relation predictions. Running its upstream prompt service is outside this task. No pretrained model, API key or corpus download is used. The target is the graph of reported literature evidence, not a nutritional risk estimate. The simulated records are not factual claims or validation on human subjects.','',
'The verifier executes the pinned identifier bridge merge and representative mapping on collection-scoped IDs before calling pipeline.postprocess_relations in a separate worker. It checks the reducer source digest before loading it. Only integer sentence labels cross back. For both clean and recovered labels the original hierarchical within-document reducer and adapted aggregate_relations compute document calls and rounded association support and effect direction. A standalone file cannot supply the graph. PROVENANCE.md records the line mapping and the two pseudocode boundary differences.','',
'Each suite has 48 independent collections, 230,400 article–pair blocks, 15,360 edges and 23,040 audited sentence readings. Four collections form each regime. Real diet, phenotype, protein, metabolite and microbial entity types appear in synthetic evidence panels. Study mix, opposing findings, passage context, partially shared reader mistakes, source-specific missingness, class reliability and archive-specific contrast and null coding vary. A latent study topic can disagree with the dominant evidence for an edge. Gold labels are the clean per-sentence readings, even when these conflict with the topic.','',
'The reference jointly aligns five adapter conventions with within-batch agreement, sparse adjudication and evidence for the same pair outside the batch. It estimates partially pooled confusion models with special treatment for copied readings. It propagates likelihoods in both directions between passages, article findings and recurring edge interpretations, with leave-one-out context at both levels. Smoothing constants are fixed modelling choices. There is no generator import, training, per-panel selection or seed lookup.','',
'## Acceptance and reproducibility','',
'The public contract pins set membership, row alignment, identifier scope, missing readings, unordered endpoints, sign, audit overrides, document priority and ties, rounding, zero denominators and both sets of inclusive ceilings. There is no clock or causal window. Signed document error counts spurious direction on neutral claims as well as missed and reversed direction. The first pilot measured only losses from nonzero signs. It was superseded before final validation.','',
'The dev suite starts at 34092857. The independent final suite starts at '+read('blind.seed').strip()+'. Each base is offset by 0 through 3 and combined with its panel index. Additional calibration used 704869 and the first asymmetric pilot used 2749718431 for a preliminary generalization check. An intermediate validation suite (2440348920) was reclassified as calibration after revealing sensitivity in the worst-case limits. The support ceiling was revised from 0.0245 to 0.0253. Sign loss now has a stricter 0.0425 ceiling in primary-evidence panels and a 0.0525 ceiling for panels with at least one-third contextual rows. This protects the primary-evidence panels from excess slack while allowing higher ambiguity in contextual passages. The six pooled caps did not change. The reference was fixed before drawing the final independent base. All reported results below come from the final task.','',
'The image was built from environment as bmebench-a-bme-339-bioinformati-relation-extraction-f:dev on the authorized ARM64 neuro-signal base. The private run.sh uses two CPUs, two-thread numerical libraries, no network, no GPU, automatic removal and a 3 GiB memory and swap cap. certify.sh runs the starter and reference smoke checks followed by two runs per suite. The dev path runs test.sh and the independent path invokes the same verifier with a seed argument, with exit zero corresponding to 1.0. controls.sh runs the four negatives through test.sh. Harbor parsed task.toml. These are container verifier runs, not a live frontier agent evaluation.','',
'| Run | Reward | Seconds | Peak cgroup MiB | SHA-256 of all returned label bytes |','|---|---:|---:|---:|---|')
times=[]
for mode in ('dev','blind'):
    for t in ('1','2'):
        run=mode+t
        lines=read(run+'.log')
        assert get(run)==get(mode+'1') and len(get(run))==13
        assert not any(counts(run).values())
        assert get(run)==get(mode+'1')
        if mode=='dev':
            assert lines.rstrip().endswith('1.0')
        digest=re.search(r'digest (\w+)',lines)[1]
        assert digest in read(mode+'1.log')
        secs,mem=re.search(r'elapsed ([.0-9]+) memory.peak (\d+)',lines).groups()
        times.append(float(secs))
        add(f'| {run} | 1.0 | {secs} | {int(mem)/2**20:.2f} | {digest} |')
assert max(times)<=120
add('',f'The 600 s verifier budget gives {600/max(times):.2f}× the slowest run. Both suites reproduced the full prediction digest and all scores.','',
'## Margins','', 'Headroom is 100 × (limit − loss) / limit. Worst means the regime using the largest fraction of its applicable limit, separately for each loss. The direction cap depends on the observed contextual fraction, so each worst direction entry gives the raw loss and applicable cap. The pooled result is computed from summed numerators and denominators. An easy individual regime can have more room.','',
'| Gate | Limit | Dev | Margin | Independent | Margin |','|---|---:|---:|---:|---:|---:|')
for scope,label in enumerate(['Pooled','Worst']):
    for name,lim,x,y in zip(names,limits[scope],stats('dev1')[scope],stats('blind1')[scope]):
        if scope==1 and name=='Direction loss':
            a,x,lx=binding('dev1',3)
            b,y,ly=binding('blind1',3)
            add(f'| Worst direction | By context | {x:.8f} / {lx} ({a}) | {100*(1-x/lx):.2f}% | {y:.8f} / {ly} ({b}) | {100*(1-y/ly):.2f}% |')
            continue
        add(f'| {label} {name} | {lim} | {x:.8f} | {100*(1-x/lim):.2f}% | {y:.8f} | {100*(1-y/lim):.2f}% |')
add('','Both suites had zero hard violations, zero failed ceilings, no changed audits and no invalid composition or replacement labels. Binary integrity, output and preservation requirements are exact and have no numerical slack.','',
'## Negative controls','',
'| Control | Reward | Mechanism and failure |','|---|---:|---|',
'| nop | 0.0 | Starter passes through the first export and changes adjudicated rows. |',
'| standalone_bypass | 0.0 | Writes an independent strong model and executes it on a small input. It leaves the integrated postprocessor untouched and fails adjudication. |',
'| decoupled_or_static | 0.0 | Missing-aware plurality preserves audits but loses '+str(len(counts(controls[2])['pooled']))+' pooled axes. |',
f'| strong_competent_baseline | 0.0 | Fails {len(false["pooled"])} pooled axes and at least two local caps together in {n_bad} regimes. |','',
'The strong baseline enumerates all 32 adapter orientations for each mapping using pairwise agreement, family discounts and audit anchors. It performs ten iterations of semi-supervised confusion estimation with local-to-global shrinkage and section-weighted leave-one-out document and cross-article smoothing. It follows every schema and hard constraint. The miss column illustrates the trade-off with false support.','',
'| Control or regime | Sentence | Miss | False support | Direction | Support | Effect | Local or pooled failures |','|---|---:|---:|---:|---:|---:|---:|---|')
for control in controls[2:]:
    for k,v in get(control).items():
        if control==controls[2] and k!='pooled': continue
        key=control+' pooled' if k=='pooled' else k
        add('| '+key+' | '+' | '.join(f'{x:.8f}' for x in v)+' | '+', '.join(counts(control)[k])+' |')
add('','### Local oracle results','','Each cell gives dev / independent. An asterisk marks a panel with at least one-third contextual rows on both runs.','','| Panel | Sentence | Miss | False support | Direction | Support | Effect |','|---|---:|---:|---:|---:|---:|---:|')
for k,dev in get('dev1').items():
    if k=='pooled':continue
    assert cap('dev1',k)==cap('blind1',k)
    mark='*' if cap('dev1',k)[3]>.05 else ''
    add('| '+k+mark+' | '+' | '.join(f'{x:.6f} / {y:.6f}' for x,y in zip(dev,get('blind1')[k]))+' |')
add('','## Independent implementation checks','','Private check_graph.py independently enumerates label multisets through length eight, checks identifier clustering against source concepts and reconstructs graph scores from raw clean labels on three panels. The terminal output follows.','','```text',read('check.log').strip(),'```','','Per-regime oracle scores and resource logs are retained in dev1.log, dev2.log, blind1.log and blind2.log. Public file digests are in PUBLIC-HANDOFF.md.')
(root/'A-REPORT.md').write_text('\n'.join(doc)+'\n')
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['identifier bridge normalization','multi-extractor biomedical relation calibration','hierarchical within-article evidence reduction','cross-study association support and signed effect synthesis'],wrong_controls_failed=4,strong_baseline_failed_regimes=n_bad)
(root/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
