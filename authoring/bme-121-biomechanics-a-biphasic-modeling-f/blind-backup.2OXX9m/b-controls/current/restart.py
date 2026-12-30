exec(open('/tests/grade.py').read().split('\ntry:\n    build()')[0])
build()
sys.path.insert(0,str(work))
import wall
source=(work/'fit.py').read_text()
source=source.replace('    return transfer(case,np.r_[ans.x[:7],mode])','    print("screen",[(f,k) for f,k,z in best],"mode",mode,"omitted",np.setdiff1d(np.arange(15),good),"cost",ans.cost,"estimate",ans.x[:7]); return transfer(case,np.r_[ans.x[:7],mode])')
i=6
c,m=generate(i,solve)
print('true',m,'bad',np.argsort(c['pressure'])[:4])
fine=dict(c,n=2*c['n'])
target=fields(fine,m,solve(fine,m,loads),2)
denom=np.maximum(distance(fields(c,m,solve(c,m,loads),1),target),1e-12)
print('denominators',denom)
def score(v):
    return distance(fields(c,v,wall.sweep(c,v,loads),1),target)/denom
for mode in [0]:
    code=source if mode=='auto' else source.replace('for mode in [0,1]:',f'for mode in [{mode}]:')
    code=code.replace("max_nfev=45","max_nfev=450").replace("max_nfev=35","max_nfev=150")
    code=code.replace("    return transfer(case,np.r_[ans.x[:7],mode])","    return transfer(case,np.r_[ans.x[:7],mode])")
    code=code.replace("    print(\"screen\"", """    for init in ([10,1.5,4.5],[14,2,5],[18,2.5,6]):
        seed=ans.x.copy()
        seed[1:4]=init
        trial=refine(seed)
        print(init,trial.cost)
        if trial.cost<ans.cost: ans=trial
    print("screen" """.rstrip())
    ns={}
    exec(code,ns)
    print(mode,score(ns['identify'](c)))
print('known latent transfer',score(ns['transfer'](c,m)))
