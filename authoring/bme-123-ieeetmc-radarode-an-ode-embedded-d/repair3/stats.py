from pathlib import Path
import json,sys
def data(n):
 return json.loads((Path(n)/'results.json').read_text())
def metrics(n):
 return {c['name']:c for c in data(n)['cases'] if 'limit' in c}
def margin(c):
 return 100*(1-c['value']/c['limit'])
if __name__=='__main__':
 for n in sys.argv[1:]:
  print(n,data(n)['counts'])
  m=metrics(n)
  if not m:continue
  for key in ['R','RR','T','wave','cycle']:
   c=max((v for k,v in m.items() if k.endswith('/'+key) and 'pooled' not in k),key=lambda c:c['value'])
   q=m['pooled/'+key]
   print(c['name'],round(c['value'],7),round(margin(c),3),q['value'],round(margin(q),3))
