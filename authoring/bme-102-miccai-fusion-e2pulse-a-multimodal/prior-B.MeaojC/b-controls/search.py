exec(open('/private/cal.py').read().split('for period')[0])
import itertools
out=[]
for args in itertools.product([40,42,53.33,63,64,65,66,68,70],[5.,5.5,6],[.14,.25,.5,.65],[1.1,1.25,1.4]):
 scores=[]
 for i in range(3):
    y,e,u=contact(np.random.default_rng(i),*args)
    m,l=measure(y,t,decode.decode(net,e,u),t)
    scores.append(m)
 m=np.mean(scores,0)
 out.append((max(m/pooled),args,m.round(4)))
for row in sorted(out)[:15]:print(row)
