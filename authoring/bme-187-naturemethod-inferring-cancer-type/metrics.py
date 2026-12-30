import sys,json
for tag in sys.argv[1:]:
 d=json.load(open('results/'+tag+'.json'))
 if 'pooled' not in d['metrics']:print(d['cases'][-1]);continue
 print(tag,[round(m["value"],5) for m in d["metrics"]["pooled"].values()])
 for m in d['metrics']['regimes'].values():print('  ',*(round(x,5) for x in m['means']))
