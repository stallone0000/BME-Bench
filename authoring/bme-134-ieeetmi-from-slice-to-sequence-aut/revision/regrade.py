from pathlib import Path
import json,sys
sys.path.insert(0,'/tests')
exec(Path('/tests/grade.py').read_text().split('cases=[{')[0])
for name in sys.argv[1:]:
 p=Path('/raw')/name
 data=json.loads((p/'results.json').read_text())
 assert data['counts']['total']==97
 totals=[]
 for i,key in enumerate(profiles):
  batch=data['cases'][8*i:8*i+8]
  total=np.array([[x['sums'],x['counts']] for x in batch]).sum(axis=0)
  totals.append(total)
  result=check(total,i)
  assert result['values']==data['families'][key]['values']
  data['families'][key]=result
  for x in batch:x['pass']=not result['failed']
 pool=check(np.sum(totals,axis=0),-1)
 assert data['families']['pooled']['values']==pool['values']
 data['families']['pooled']=pool
 data['cases'][-1]['pass']=not pool['failed']
 count=sum(x['pass'] for x in data['cases'])
 data['counts'].update({'pass':count,'fail':97-count})
 out=Path('/out')/name
 out.mkdir(exist_ok=True)
 (out/'results.json').write_text(json.dumps(data,indent=2,allow_nan=False))
 (out/'reward.txt').write_text('1.0\n' if count==97 else '0.0\n')
 print(name,count)
