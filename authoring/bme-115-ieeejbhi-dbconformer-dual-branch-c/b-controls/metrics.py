import json,glob,sys
for f in sys.argv[1:]:
 d=json.load(open(f))
 print(f,d['counts'],d.get('peak_bytes'))
 c=d['cases']
 print('confident',sum(abs(i.get('clean_margin',0))>=3 for i in c))
 for a in 'field erased gain temporal weights margin'.split():
    l=[i for i in c if i['name'].endswith('/'+a)]
    if l:
        print(a,[(round(i['value'],9),round(100*(1-i['value']/i['limit']),2),i['name']) for i in [l[-1],max(l[:-1],key=lambda i:i['value'])]],sum(not i['pass'] for i in l))
 print(d['families'])
