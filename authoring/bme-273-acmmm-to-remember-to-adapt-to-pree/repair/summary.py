import json,sys
for f in sys.argv[1:]:
    r=json.load(open(f))
    m=r['metrics']
    print(f,r['counts'],r['elapsed_sec'])
    print([round(x,7) for x in m["pooled"].values()])
    print([round(max(d[k] for d in m['regimes'].values()),7) for k in ['gain_adj','light','motion','noise','spectrum']])
    print([(c["id"], c["detail"]) for c in r["cases"] if not c["passed"]])
