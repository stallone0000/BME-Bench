from summary import *
from design import data, devs, caps, groups, group
assert caps==limit
def final(name):
    return 'final/'+{'dev':'dev_update','validation':'blind_run','regression':'validation_repeat'}.get(name,name)
r=(here/'notes.md').read_text().replace('Five acquisition regimes','Five acquisition blocks')
r+='''## Calibrating the exposure regimes

The original twelve-pair block gates were sensitive to the random mix of gel curvature, drift and fluorescence texture. For example, a preliminary combined-stress calibration margin reached 29.77%, while chromatic round-trip headroom fell to 10.62% on another draw. All three exploratory suites scored 1.0 but missed the requested headroom band. Those suites became calibration data. Their original logs are retained under `r1/fresh`, `r1/hold1` and `r1/hold2`. They are excluded from the final blind validation.

The final protocol evaluates five actual exposure conditions. High slip, for example, covers both the anisotropic and compound blocks. The same pair may belong to multiple exposure regimes, so a failure affecting a specific stressor cannot be diluted across the entire pool. Each limit uses a mean over 24 or 36 pairs. Individual twelve-pair block means are diagnostic. All 60 pairs have separate hard checks. The pooled mean weights all 60 pairs uniformly. The solver and generator were unchanged during this revision. For each of the 36 inequalities, `r1/verify_locks.py` constructs a vector of five nonnegative block means that violates only that inequality. The resulting witnesses in `r1/final/independent_locks.json` establish algebraic nonredundancy, without assuming that arbitrary metric combinations can physically be realized.

The rows below apply the final thresholds to unrounded calibration block means before inverse refinement. Each range covers every pooled and per-regime gate. Headroom is 100 × (limit − observed) / limit.

'''
r+=table([['Calibration base seed','Min %','Max %']]+[[b,*[f'{v:.2f}' for v in stats(d)]] for b,d in zip([4216000,6216000,9216000,14216000,18421600,28421600],data)])
r+='''## Final Docker evidence

The first check after locking thresholds (39421600) passed 19/19. Strong-attenuation round-trip margin was 14.50%. I kept the limits fixed and added one damped inverse refinement. It weights the forward residual by the inverse volume ratio, pulls the reverse residual back through the physical Jacobian and accepts only a decrease in measured two-way error. The resulting repeat on 39421600 is a regression check.

The development base seed is 4216000. The fresh base seed is 58421600. Each adds 100 times the zero-based block number plus the zero-based pair number. Both scripts are identical apart from the base seed. The blind seed was reserved after the exposure design and inverse refinement were frozen. It passed every gate on the first run. The development low-slip E margin was 24.014%, so the sole subsequent change tightened that limit from 0.00143 to 0.00142 µm. The solver, seed sets and measurement code stayed fixed. All eight runs were repeated in Docker under the stricter contract. Each repeat reproduced the complete unrounded measurements exactly. Earlier receipts are in `r1/final/pre_tighten`. Every phantom, tissue, detector trace, bead association and image noise draw is regenerated. All controls use development seeds. The runner `r1/run` builds no data cache. It launches a new container from the task image for each run with network disabled, one GPU, a two-CPU quota and the four two-thread environment settings. It mounts the private artifacts read-only and writes receipts to the named run directory. These are direct Docker measurements with the task verifier. No new Harbor solver attempt is claimed.

'''
assert (here/'final/unseen/verify_bme216.py').read_bytes()==(t/'tests/verify_bme216.py').read_bytes().replace(b'4216000',b'39421600')
assert (here/'final/blind/verify_bme216.py').read_bytes()==(t/'tests/verify_bme216.py').read_bytes().replace(b'4216000',b'58421600')
matrix=[['Run','Reward','Checks','Seconds','480 s ratio','Peak GPU MiB','Peak RSS MiB']]
wrong=[['Control','Pooled misses',*labels[1:]]]
runinfo={}
for n in ['dev','regression','validation',*controls]:
    run=final(n)
    results=read(run)
    m=results['metrics']
    before=read(run.replace("final/", "final/pre_tighten/"))["metrics"]
    assert all(before[k]==m[k] for k in ("blocks", "regimes", "pooled"))
    replay=next(c["detail"] for c in results["cases"] if c["name"]=="reversed_order_determinism")
    assert all(r[k]==0 for r in replay.values() for k in ("max_df","max_du","max_dv"))
    count=results['counts']
    assert count['total']==19 and reward(run)==float(n not in controls)
    assert [m['pooled_limits'][k] for k in 'ABCDEF']==limit[0]
    assert [list(x['detail']['limits'].values()) for x in results['cases'] if x['name'].endswith('_regime_sla')]==limit[1:]
    assert all(c['passed'] for c in results['cases'] if not c['name'].endswith(('_regime_sla','_block_bounds'))),n
    for measured,expected in zip(scores(run),group([None]+[list(block.values()) for block in m['blocks'].values()])):
        assert max(abs(x-y) for x,y in zip(measured,expected))<1e-12
    matrix.append([n,reward(run),f"{count['pass']}/19",m['elapsed_sec'],f"{480/m['elapsed_sec']:.2f}",m['peak_gpu_mib'],m['peak_rss_mib']])
    runinfo[n]=dict(reward=reward(run),elapsed_sec=m['elapsed_sec'],checks=count['pass'])
    if n in controls:
        failed=failures(run)
        assert len(failed)==5 and all(v!='–' for v in failed)
        wrong.append([n,''.join(k for k,v in m['pooled'].items() if v>m['pooled_limits'][k]),*failed])
        runinfo[n]['failed_regimes']=sum(v!='–' for v in failed)
    else:
        runinfo[n]['margin_range_pct']=stats(scores(run))
r+=table(matrix)
r+='The following letters indicate missed ceilings. A measures tissue displacement, B raw localization tail, C log-volume, D strain, E two-way inverse consistency and F calibration.\n\n'
r+=table(wrong)
r+=table([['Control',*'ABCDEF']]+[[n,*[f'{v:.7f}' for v in scores(final(n))[0]]] for n in controls])
for n in ['dev','regression','validation']:
    r+='### '+n.capitalize()+' measurements and margins\n\n'+numtable(scores(final(n)))
assert read('dev0')['metrics']['regimes']==read('final/dev')['metrics']['blocks']==read('dev')['metrics']['regimes']
for run,previous in [('dev','dev'),('regression','validation')]:
    for after,before in zip(scores(final(run)),scores('final/'+previous)):
        assert all(x==y for k,x,y in zip('ABCDEF',after,before) if k!='E')
        assert after[4]<=before[4]+1e-8
r+='Before the inverse refinement, the development measurements reproduced all 30 earlier unrounded block means. After refinement, all forward and calibration measurements remain identical. Reverse-order fresh-instance replay compares all three offset tables and both final maps. All replay differences were exactly zero. The logs retain every replay difference and every per-block hard-check result. Run `r1/rerun` from this private directory to build the specified image, execute a clean replay, check the unrounded metrics and remove the image.\n'
print(r)
(here/'final/report.md').write_text(r)
(here/'final/evidence.json').write_text(json.dumps(runinfo,indent=2))
