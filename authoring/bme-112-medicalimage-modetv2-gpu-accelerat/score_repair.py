import sys,json
for name in sys.argv[1:]:
 rows=json.load(open('repair/'+name+'/results.json'))['cases']
 print(name,rows[0])
 for i,r in enumerate(rows[1:]):
  print(i,r['family'],*[round(x*1000,4) for x in r['scores'].values()])
