import json,sys
for name in sys.argv[1:]:
 s=open(name).read()
 r=json.loads(s[s.index('{'):])
 print(name, r['counts'],r['elapsed_sec'],r['peak_rss_mib'])
 for name,row in [*r["regime_metrics"].items(),("pool",r["pooled_metrics"])]:
    print(name[:4],*(f"{x['rate']:.5f}" for x in row.values()))
