from measure import *
import statistics as st
for names in [['dev1','fresh1','panel2-1','panel3-1','panel4-1'],['small_'+n for n in ('dev','first','second','third','fourth')]]:
 rows=[]
 for name in names:
    d=get(name)
    v=vals(d)
    exc=[(k,round(x,2)) for k,x in v.items() if not 15<=x<=24]
    print(name,d['summary']['reward'],round(min(v.values()),2),round(max(v.values()),2),exc)
    rows.append(v)
 combined={k:st.mean(x[k] for x in rows[1:]) for k in rows[0]}
 print('pooled',[(k,round(x,4)) for k,x in combined.items() if not 15<=x<=24])
 print(min(combined.values()),max(combined.values()),'miss',sum(not 15<=v<=24 for d in rows[1:] for v in d.values()),'metric means', [st.mean(d['Pooled',k] for d in rows[1:]) for k in get(name)['aggregates']['Pooled']['means']])
