from pathlib import Path
s=Path('../r1/brute.py').read_text()
s=s[:s.index('from workloads')]+"""sys.path.insert(0,'/workspace')
from regimes import plate
from reference import solve_exact
import engine
m,c=engine.load()
b,x=plate(m,c,654331,'micro',2,3,4,2,0,2)
""" + s[s.index('r=np.random'):]
s=s.replace('[-1,1,2],[1,-1,2]','[-1,1,2],[-1,-1,2]').replace('b[\'window\']=np.array([1,1,0])',"""b['window']=np.array([1,0,1])
b['balance']=np.array([1])
b['flow']=r.uniform(.05,3,b['flow'].shape)
b['reset']=np.array([[.61,.59],[.43,.57]])
b['seal']=r.uniform(.1,.95,(2,2,3))""")
s=s.replace('def direct(n,d):','def direct(n,d,e):').replace('                g/=g.sum()',"""                i,j,k=b['order'][t]
                for ch,u in [(i,s[k]),(j,states[:,i]),(k,states[:,j])]:
                    g*=b['flow'][t,ch,u,s[ch],states[:,ch]]
                g/=g.sum()""").replace("pulse'][d if","pulse'][(d if t==0 else e) if")
s=s[:s.index('    post=np.stack')]+"""    mass*=b['routing'][n,d]*b['reset'][n,e]*b['seal'][d,e,spend[:,0]]
    return [np.stack([np.bincount(row,weights=mass*(spend[:,0]==q),minlength=24)
                      for row in seq[:,1:].T]) for q in (0,1)]
perms=[]
for left,right in itertools.product(itertools.permutations(range(2)),repeat=2):
    a,h=[direct(n,left[n],right[n]) for n in range(2)]
    for q in range(2):
        u,v=a[q],h[1-q]
        perms.append(np.stack([u*v[0].sum(),v*u[0].sum()]))
""" + s[s.index('p=sum(perms)'):]
s=s.replace('distribution(b,x)','solve_exact(x,b)').replace("print('mapping posterior',perms[0][0,0].sum()/sum(perms)[0,0].sum())","print('joint assignment and volume probabilities',[float(t[0,0].sum()/sum(perms)[0,0].sum()) for t in perms])")
Path('brute.py').write_text(s)
