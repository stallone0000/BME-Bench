"""Independent dense posterior on small paired chromosomes."""
import itertools, math, random, subprocess
import numpy as np
from pathlib import Path
root=Path(__file__).resolve().parent

def problem(seed):
    r=random.Random(seed)
    # Homolog 0 bridge ends in an inversion from homolog 1.
    intervals=[(0,1,55),(0,56,68),(0,69,87),(0,88,100),
               (1,1,57),(1,58,76),(1,77,83),(1,84,100)]
    joins=[(1,11),(9,2),(4,5),(12,13)]
    sites=[(1,65,0.36),(0,47,0.79),(5,69,1.3),(4,45,0.73)]
    r.shuffle(sites)
    phase=r.uniform(.1,.5)
    wins=[]
    for _ in range(18):
        lo=r.randint(26,96)
        hi=r.randint(lo,100)
        wins.append((1,lo,hi,r.gauss(0,1),r.gauss(0,1),r.uniform(.35,1),r.uniform(.5,2)))
    rows=[(1,8,len(joins),len(sites),len(wins)),(1,100,35,40,phase)]
    rows+=[(1,*x) for x in intervals]+joins+sites+wins
    # C++ order by telomere ID and then unvisited circles
    # p0: 0,5 reversed; p1:3; p2:4,1; p3:7; p4:2; p5:6
    options=[]
    for j in [0,3,4,7,2,6]:
        vec=[]
        if j in (0,4):
            distal={0:5,4:1}[j]
            strand=-1 if j==0 else 1
            for i,cut,w in sites:
                if i not in (j,distal): continue
                for s in [-1,1]:
                    arr=np.zeros((2,101))
                    if i==j:
                        h,_,b=intervals[i]
                        arr[h,cut+1:b+1]=s
                    h,a,b=intervals[distal]
                    if i==distal:
                        if strand==1: a=cut+1
                        else: b=cut
                    arr[h,a:b+1]=s
                    vec.append((w,arr))
        else:
            h,a,b=intervals[j]
            for s in ([-1,1] if j in (3,7) else [-1,0,1]):
                arr=np.zeros((2,101))
                arr[h,a:b+1]=s
                vec.append((1 if s else 2,arr))
        options.append(vec)
    sizes=list(map(len,options))+[2]
    design=np.array([[x[:,lo:hi+1].mean(1) for _,lo,hi,*_ in wins] for v in options for w,x in v])
    states=np.array(list(itertools.product(*(range(s) for s in sizes))))
    indices=states+np.cumsum(sizes)-sizes
    u,v=design[indices[:,:-1]].sum(1).transpose(2,0,1)
    y,c,st,sc=np.asarray(wins).T[3:]
    err=((u+v-y)/st)**2+(((u-v)*(1-2*states[:,[-1]])-c)/sc)**2
    prior=np.array([w for o in options for w,x in o]+[1-phase,phase])
    prob=prior[indices].prod(1)*np.exp(-.5*err.sum(1))
    truth=np.bincount(indices.ravel(),np.repeat(prob/prob.sum(),len(sizes)))
    return ''.join(' '.join(map(str,row))+'\n' for row in rows),truth
cases=[problem(i) for i in range(50)]
text=str(len(cases))+'\n'+''.join(x for x,y in cases)
actual=np.fromstring(subprocess.check_output([root/'ref'],input=text.encode()),sep=' ')
error=np.max(abs(actual-np.concatenate([y for x,y in cases])))
print('50 dense posteriors, 1152 states each, maximum error',error)
assert error<1e-10
