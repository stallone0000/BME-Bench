import sys,json,statistics
for name in sys.argv[1:]:
 c=json.load(open('pulse/'+name+'/logs/verifier/results.json'))['cases']
 print(name,len(c),c[-1])
 for k,lim,cap in zip(c[0].get('errors',{}),[1,.31,.729,1.41,8.14],[1.09,.347,.8,1.795,8.8]):
  v=[u['errors'][k]*1000 for u in c[:12]]
  print(k,*(round(100*(1-a/b),2) for a,b in [(statistics.mean(v),lim),(max(v),cap)]),*[round(a,4) for a in v])
