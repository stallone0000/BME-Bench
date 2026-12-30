import json,sys
for file in sys.argv[1:]:
 d=json.JSONDecoder().raw_decode(open(file).read().split('RESULT\n')[1])[0]
 print(file,d['counts'])
 for group in [[c['mean'] for c in list(d['families'].values())[-1:]], [c['mean'] for c in list(d['families'].values())[:-1]], [c['errors'] for c in d['cases'] if 'errors' in c]]:
  if group: print(' '.join('%s=%.5g'%(k,max(c[k] for c in group)) for k in group[0]))
