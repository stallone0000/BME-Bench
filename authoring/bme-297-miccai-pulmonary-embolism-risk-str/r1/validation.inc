# Separate the two stress checks from the predetermined multi-seed evaluation.
import copy
s+="""
## Additional checks on the final freeze

The 10,752-tree stress run passed 49/49 in 139.228 s (4.31× against 600 s, 3.88× against the 540 s worker budget using total verifier time). G03 S had 26.96% headroom. A separate release-size run with seed 767162049 passed 49/49 in 56.718 s. Its G01 S and G02 S margins were 14.52% and 27.94%. These demonstrate real variation in patent spill. The table below includes all runs on the final freeze that used new seeds. Each raw report is under `r1/logs/` with the given directory name.

The final independent validation cohort consists of four equal shards defined before execution in `r1/validation-plan.txt`. Each uses the exact released verifier workload with a different seed. All four must pass independently. For a higher-precision estimate of the 30 margins, average the unrounded losses for each group and axis across all four shards, equivalent to concatenating the cases within each regime. This is a statistical check on the frozen task. The grader itself always judges a single complete run. Individual margins can lie outside the design band.

| Log | Seed | Trees | Reward | Seconds | 540 s / time | Min–max margin % | Outside 15–24% |
|---|---|---|---|---|---|---|---|
"""
runs=[]
status['validation_runs']=[]
for name,seed in [('blind4',802965431),('same_size',767162049)]+[(f'shard-{n}',n) for n in range(45901631,45901635)]:
    d=read(name)
    assert all_ok(d) and d['counts']['pass']==49 and d['reward']==1
    assert d['total_trees_evaluated']==(10752 if name=='blind4' else 3584)
    assert limits(d)==limits(dev)
    stats=hr(d)
    lo,hi=min(stats),max(stats)
    outside={k:round(val,2) for k,val in zip(continuous(d),stats) if not 15<=val<=24}
    print(name,d['elapsed_sec'],lo,hi,outside)
    annotations=', '.join(f'{k} {val:.2f}%' for k,val in outside.items()) or 'None'
    s+=f"| {name} | {seed} | {d['total_trees_evaluated']} | 1.0 | {d['elapsed_sec']} | {540/d['elapsed_sec']:.2f}× | {lo:.2f}–{hi:.2f} | {annotations} |\n"
    status['validation_runs'].append(dict(seed=seed,reward=1.,elapsed_sec=d['elapsed_sec'],trees=d['total_trees_evaluated'],outside_target_pct=outside,evidence=f'r1/logs/{name}'))
    if name.startswith('shard-'):
        assert d['elapsed_sec'] <=135
        runs.append(continuous(d))
agg=copy.deepcopy(dev)
for k,c in continuous(agg).items():
    c['value']=mean(r[k]['value'] for r in runs)
    c['headroom_pct']=100*(1-c['value']/c['limit'])
lo,hi=min(hr(agg)),max(hr(agg))
print('Validation',lo,hi)
status['validation_cohort']=dict(seeds=list(range(45901631,45901635)),trees=14336,replicates_passed=4,min_headroom_pct=round(lo,2),max_headroom_pct=round(hi,2))
s+=f"""
### Independent four-shard estimates

All four runs passed 49/49. The independent 14,336-tree cohort had margins of {lo:.2f}–{hi:.2f}% across all 30 comparisons.

"""+table(agg,'value','.7g')+'\n\nPercent margins\n\n'+table(agg,'headroom_pct','.2f')+'\n\n'
assert 15<=lo<=hi<=24
