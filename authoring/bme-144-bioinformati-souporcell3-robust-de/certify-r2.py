"""Check scored controls, exact replays, source freeze and margins. Emit private handoff."""
from pathlib import Path
import hashlib,json,sys,ast
from statistics import mean

a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
r=a/'r2-results'
h={node.targets[0].id:ast.literal_eval(node.value) for node in ast.parse((t/"tests/hidden_suite.py").read_text()).body if isinstance(node,ast.Assign)}
caps=h['CAPS']
reg=h['REGIME_ORDER']
axes=list(caps['Pooled'])
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def table(d):return {**d['metrics']['regimes'],'Pooled':d['metrics']['pooled']}
def canonical(d):
    return {e:{k:v for k,v in m.items() if k not in ('lane_sec','disc_sec')} for e,m in d['metrics']['experiments'].items()}
def stats(name):
    d=json.load((r/name/'results.json').open())
    ratios={g:[100*(1-v/caps[g][key]) for key,v in row.items()] for g,row in table(d).items()}
    flat=sum(ratios.values(),[])
    print(name,d['counts'],d['reward'],d['resources'],round(min(flat),3),round(max(flat),3))
    print('outside',[(group,k,round(y,3)) for group,row in ratios.items() for k,y in zip(axes,row) if y<15 or y>24][:10])
    return d,ratios
if sys.argv[1:]:
    for n in sys.argv[1:]:stats(n)
    sys.exit()
positive=['dev','dev-repeat','validation','validation-repeat','independent','independent-repeat']
negative=['r1_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop','independent_refit']
results={}
margins={}
band_misses={}
fail={}
for name in positive+negative:
    d,ratios=stats(name)
    results[name]=d
    run=r/name
    src=t/'solution' if name in positive else a/'a-controls'/name
    for f in src.iterdir():
        assert digest(f)==digest(run/'submission'/f.name)
    for f in (t/'tests').iterdir():
        data=f.read_text()
        if name in positive and not name.startswith('dev') and f.name=='hidden_suite.py':
            seed_file = name.split('-')[0] + '-seed'
            data=data.replace('BASE_SEED = '+str(h['BASE_SEED']),'BASE_SEED = '+(r/seed_file).read_text().strip())
        assert data==(run/'tests'/f.name).read_text()
    assert float((run/'reward.txt').read_text())==d['reward']==float(name in positive)
    assert len(canonical(d))==24 and d['counts']['total']==88
    assert all(c['pass'] for c in d['cases'] if not c['id'].endswith(('_cap','_floors')))
    fail[name]={g:[key for key,val in row.items() if val>caps[g][key]] for g,row in table(d).items()}
    assert sum(len(x) for x in fail[name].values()) == sum(not c['pass'] and c['id'].endswith('_cap') for c in d['cases'])
    if name in positive:
        flat=sum(ratios.values(),[])
        margins[name]=[min(flat),max(flat)]
        band_misses[name] = {group+"."+axis:value
                             for group,values in ratios.items()
                             for axis,value in zip(axes,values) if not 15<=value<=24}
        assert max(flat)<=28
        if band_misses[name]:
            print("MARGIN EXCEPTION",name,band_misses[name])
        assert d['resources']['elapsed_sec']<=960/4
        assert min(e['min_recall'] for e in canonical(d).values())>=.80
        assert min(e['ari'] for e in canonical(d).values())>=.83
    else:
        assert all(fail[name][g] for g in caps)
assert all(len(fail['strong_competent_baseline'][g])>=2 for g in reg)
assert all(len(fail['r1_winner'][g])>=4 for g in caps)
for name in ('dev','validation','independent'):
    assert canonical(results[name])==canonical(results[name+'-repeat'])
    assert table(results[name])==table(results[name+'-repeat'])
assert canonical(results['dev'])==canonical(json.loads((r/'match-dev/results.json').read_text()))
assert canonical(results['validation'])==canonical(json.loads((r/'match-new/results.json').read_text()))
assert 'PASS all experiment' in (r/'replay.log').read_text()
assert 'PASS:' in (r/'assay.log').read_text()
assert 'PASS:' in (r/'interventions.log').read_text()
assert (r/'frozen.sha256').read_text().strip()
for line in (r/'frozen.sha256').read_text().splitlines():
    hashcode,filename=line.split()
    assert digest(t/filename)==hashcode
runtime=max(results[n]['resources']['elapsed_sec'] for n in positive)
rss=max(results[n]['resources']['combined_peak_rss_mib'] for n in positive)
status={
    'status':'ready_for_b','round':2,'task_id':a.name,'subdomain':'T05_CSB','stack':'compbio-gpu','gpu_required':False,
    'commit_sha':'97fbf4de5d2308a8eae0adf3e976ab7d8c8e52b6','experiments_per_suite':24,
    'regime_count':4,'lanes_per_experiment':4,'oracle_checks_passed':88,'oracle_checks_total':88,
    'dev_and_validation_repeats_exact':True, 'independent_seed':int((r/'independent-seed').read_text()),'validation_seed':int((r/'validation-seed').read_text()),
    'reward':{n:d['reward'] for n,d in results.items()},'wrong_controls_failed':len(negative),
    'strong_baseline_failed_regimes':sum(bool(fail[negative[1]][g]) for g in reg),
    'strong_baseline_multi_axis_regimes':sum(len(fail[negative[1]][g])>1 for g in reg),
    'headroom_by_suite_pct':margins,
    'all_final_runs_within_15_to_24_pct':not any(band_misses.values()),
    'margin_review_needed':any(band_misses.values()), 'docker_cleanup_log':'r2-results/cleanup.log',
    'outside_headroom_band_pct':band_misses,
    'dev_validation_headroom_pct':[min(margins[x][0] for x in ['dev','validation']),max(margins[x][1] for x in ['dev','validation'])],
    'extra_stress_seed':691300745,
    'extra_stress_report':'r2-results/match-stress/results.json',
    'extra_stress_note':'Earlier regression run under provisional caps. Against final ceilings, 7.82 to 26.83 percent margin.',
    'continuous_error_headroom_pct':[min(v[0] for v in margins.values()), max(v[1] for v in margins.values())],
    'oracle_max_verify_sec':runtime,'oracle_min_runtime_headroom':960/runtime,'verifier_timeout_sec':1080,
    'oracle_peak_mib':rss,'manifest':'r2-results/frozen.sha256','docker_tag':'bmebench-a-'+a.name+':r2',
    'real_system_mechanisms':['Annealed Rust donor projection with locks and droplet reliabilities','Complementary RNA sublibraries with partial barcodes','Latent diploid state and doublet inference','Adaptive target selection and irreversible singlet transfer']
}
report=(a/'r2-intro.md').read_text()+'\n'
warning = ('**Margin exception for Role B.** The development and validation suites met the requested 15–24% band on all 25 cells. '
           'On the additional seed drawn after the final freeze, four cells missed that authoring target. '
           'Skew singlet had 26.47%, Sibships singlet 27.21%, Coincidence escape 13.75% and Compound escape 12.04%. '
           'All four still passed the public caps. No final run exceeded 28% slack. The independent figures are included separately. '
           'I kept that additional seed out of calibration. A uniform 15–24% margin across all sampled seeds has not been established.')
report = report.replace('## Recovery and discrimination',warning+'\n\n## Recovery and discrimination')
def line(*values):return '| '+' | '.join(map(str,values))+' |\n'
report+='## Full Docker runs\n\n'+line('Run','Checks','Reward','Seconds','MiB',*axes)
report+='|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n'
for n,d in results.items():
    report+=line(n,str(d['counts']['pass'])+'/88',d['reward'],d['resources']['elapsed_sec'],d['resources']['combined_peak_rss_mib'],*[f'{v:.5f}' for v in table(d)['Pooled'].values()])
report+=f"""
All scored control runs completed 24 experiments and passed integrity, validity, determinism and resource checks. The longest oracle run took {runtime:.3f} s, giving {960/runtime:.2f}× under the inner budget and {1080/runtime:.2f}× under the outer timeout. The largest combined oracle peak was {rss:.2f} MiB. Repeats reproduced all metrics exactly, including every individual lane and discovery score.

Development uses {h['BASE_SEED']} and validation uses {status['validation_seed']}. Independent replication uses {status['independent_seed']}. The held-out suites change only the base seed. Each cell below reports the ceiling, observed value and relative margin 100 × (1 − error / ceiling). All 25 limits bind jointly. The oracle also passed every discovery recall and ARI floor. The table uses the verifier's published units.

"""
report+=line('Group','Axis','Ceiling','Dev','Margin','Validation','Margin','Independent','Margin','Winner','Strong')
report+='|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n'
for g,row in caps.items():
    for axis,c in row.items():
        vals=[table(results[n])[g][axis] for n in ('dev','validation','independent',*negative[:2])]
        report+=line(g,axis,c,*[v for x in vals[:3] for v in (f'{x:.6f}',f'{100*(1-x/c):.2f}%')],*[f'{x:.6f}' for x in vals[3:]])
report+='\n## Failed ceiling cells by control\n\n'+line('Run',*caps)
report+='|---|---|---|---|---|---|\n'
for n in negative:report+=line(n,*[', '.join(fail[n][g]) for g in caps])
report+='\n## Progression through the four commits\n\nMean over the 24 development experiments at each lane.\n\n'+line('Run','Lane',*axes)
report+='|---|---:|---:|---:|---:|---:|---:|\n'
for n in ('dev','r1_winner','strong_competent_baseline'):
    for idx in range(4):
        report+=line(n,idx+1,*['%.5f'%mean(e['lanes'][idx][key] for e in canonical(results[n]).values()) for key in axes])
(a/'A-REPORT.md').write_text(report)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')

if any(band_misses.values()):
    print('Authoring target missed on the following runs. See A-STATUS.json for every exception.')
    for n,errors in band_misses.items():
        if errors:print(n,errors)
    sys.exit(2)
print('PASS all authoring checks')
