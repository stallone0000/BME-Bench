from population import *
from phantom import suite
from verify import counts
def audit(seed):
    lengths=[]
    witnesses=[]
    sizes=[]
    gaps=[]
    front=[]
    for group in suite(seed):
        stats=[]
        for a,(x,y) in zip(group,support(group,'/tmp/truth')):
            lengths.append(len(a['parent']))
            witnesses.append(int((np.array(a['U'])[:,1:]>.05).sum()))
            sizes.append(len(y))
            front.append(len(set(map(tuple,x))))
            for i in np.linspace(0,len(x)-1,7,dtype=int):
                assert counts(a,y[i].tolist())[0]==x[i].tolist()
            g,o,_=measurements(a,y,True)
            stats.append((x,g,o))
        th=fit(stats)
        # Convex first-order optimality gap against every simplex vertex.
        grad=.08*th
        for X,g,o in stats:
            grad+=((softmax(-7*g)+softmax(-4*o))*.5-softmax(-X@th))@X/len(stats)
        gaps.append(float(grad@th-grad.min()))
    print(seed,'max gap',max(gaps),'support',sum(sizes))
    for a in [lengths,witnesses,sizes,front]:print(min(a),np.median(a),max(a))
for seed in [519,998173]:
    audit(seed)
