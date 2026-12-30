from results import *
sets=['development','independent','replication1','replication2']
nums=[817324106,4143095457,3578638337,766507932]
def raw(n):
    text=(ROOT/'panel'/(n+'.log')).read_text()
    obj=json.JSONDecoder().raw_decode(text[text.index('{\n'):])[0]
    assert obj['counts']['pass']==73
    return {(c['family'],c['name']):c['detail']['value'] for c in obj['cases'] if isinstance(c['detail'],dict)}
all_scores=[]
for pop,seed in zip(sets,nums):
    observations=raw(pop+'-1')
    assert raw(pop+'-2')==observations
    m=margins({'values':observations})
    assert min(m.values())>=15 and max(m.values())<=24
    print(seed,min(m.values()),max(m.values()))
    all_scores.append((observations,m))
with open(ROOT/'panel-metrics.csv','w') as f:
    w=csv.writer(f)
    w.writerow(['group','axis','final_ceiling',*[field for s in nums for field in [str(s),str(s)+'_final_margin_pct']]])
    for k,v in bounds.items():
        w.writerow([*k,v,*[field for scores,m in all_scores for field in [scores[k],m[k]]]])
