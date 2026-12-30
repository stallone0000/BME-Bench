import json,subprocess,pathlib,math,itertools
here=pathlib.Path(__file__).resolve().parent
for i in range(12):
 d=json.loads((here/'original'/f'{i}.json').read_text())
 for key,par in [('mid',[2.5]*4+[.41]*2+[1.58]*2+[.1925]*2),('truth',d['target'])]:
  inp=d['replay']+' '+' '.join(map(str,par))
  arr=list(map(float,subprocess.check_output([here/'ref/bench'],input=inp.encode()).split()))
  assert len(arr)==len(d[key])
  print(i,key,max(abs(x-y) for x,y in zip(arr,d[key])),arr[:2])
  d[key]=arr
 t=len(d['phase'])
 assert all(3<=len(list(g))<=8 for _,g in itertools.groupby(d['bank']))
 assert all(.02<=x<=.48 for x in d['phase'])
 for name in ['replay','fit']:
  x=list(map(float,d[name].split())); n=int(x[2])
  assert x[:2]==[512,24] and 1<=x[3]<=1.6 and .04<=x[4]<=.08 and .2<=x[5]<=1.5
  assert sorted(x[11+6*int(m)] for m in set(x[3078:3102]))==sorted(list(range(4))*6)
  for k in range(n):
   for j in [0,13]:
    a=3102+44*k+j
    assert 5<=x[a+3]<=60 and all(5<=v<=1000 for v in x[a+4:a+7])
    assert math.hypot(*x[a+7:a+10])<1.05 and math.hypot(*x[a+10:a+13])<.3
  if name=='fit':
   rows=x[3102+44*n+84:]
   missing=[rows[84*k+12:84*(k+1)].count(-999)//3 for k in range(n)]
   assert all(v==15+(missing[0]-15+k)%5 for k,v in enumerate(missing))
 (here/'panel').mkdir(exist_ok=True)
 (here/'panel'/f'{i}.json').write_text(json.dumps(d,separators=(',',':')))
