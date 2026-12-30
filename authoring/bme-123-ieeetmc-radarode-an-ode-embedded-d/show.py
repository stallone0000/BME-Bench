import sys,json
for path in sys.argv[1:]:
 j=json.load(open(path));f=j['families'];c=j['cases']
 print(path,j['counts'])
 if 'errors' not in f.get('pooled',{}):continue
 for a in ('pooled','worst'):
    print(a,*[round(f['pooled']['errors'][m] if a=='pooled' else max(r['errors'][m] for r in f.values()),7) for m in f['pooled']['errors']])
 print([op(r[m] for r in c) for op,m in zip([max,min,min,max],['max_r_ms','min_rr_ms','min_ratio','max_ratio'])])
 print([(r['family'],r['rep'],round(r['max_r_ms'],2)) for r in c if r['max_r_ms']>13][:8])
