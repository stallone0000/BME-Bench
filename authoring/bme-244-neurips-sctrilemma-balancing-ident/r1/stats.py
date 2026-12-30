import sys,json,statistics as st
for f in sys.argv[1:]:
 print(f)
 j=json.load(open(f+'/results.json'))
 for c in j['cases']:
  if c['name'].startswith('R'):
   print(c['name'][:3],end=' ')
   for m in ['Identity','State','Context','Expression','Contrast']:
    x=[s[m] for s in c['metrics']['per_seed']]
    print('%.5f/%.1f'%(st.mean(x),100*st.stdev(x)/len(x)**.5/st.mean(x)),end=' ')
   print(' '.join('%.3f'%s['Identity'] for s in c['metrics']['per_seed']))
