import sys,json
def read(p):
 s=open(p).read()
 return json.JSONDecoder().raw_decode(s[s.index('{\n  "counts"'):])[0]
if __name__=='__main__':
 for p in sys.argv[1:]:
  x=read(p)
  for rows in [[x['cases'][-1]],x['cases'][4:-1:4],[c for c in x['cases'] if '/' in c['name']]]:
   print(p,[round(max(v),6) for v in zip(*(c['errors'] for c in rows))])
  for c in x['cases'][1:]:
   if not c['passed']:print(c['name'],[round(i,4) for i in c['errors']])
