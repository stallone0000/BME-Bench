import json,sys
for f in sys.argv[1:]:
 d=json.load(open(f+'/verifier/results.json'))
 print(f,d['counts'],d.get('seconds'))
 v=[c['value'] for c in d['cases'] if 'value' in c]
 if v:
    print('mean, worst and exam 5 (micro)')
    for row in [v[-5:],[max(v[i:-5:5]) for i in range(5)],v[25:30]]:
        print(*(round(x*1e6,2) for x in row))
