import sys,time
sys.path[:0]=['/workspace','/tests']
from pipeline import process
from phantom import generate,grid,project,np,Rotation

def metrics(inputs,truth,result):
    images,state,clean = truth
    x,p,pred = result
    def rel(a,b):
        return np.linalg.norm(a-b)/np.linalg.norm(b)
    d = x[1]-x[0]
    f = images[1]-images[0]
    g = grid(f.shape)
    def move(a):
        return np.array([g@Rotation.from_rotvec(q[:3]).as_matrix().T+q[3:6] for q in a[1:]])
    def edges(x):
        return np.concatenate([np.diff(x,axis=i).ravel() for i in range(3)])
    return [rel(x,images),rel(d,f),rel(edges(d),edges(f)),rel(pred,clean),
            np.sqrt(np.mean(np.sum((move(p)-move(state))**2,axis=-1)))]
if __name__=='__main__':
    out=[]
    for j in range(12):
        start=time.monotonic()
        args,truth=generate(int(sys.argv[1]),j)
        result=process(*args)
        print(j,round(time.monotonic()-start,2),np.round(metrics(args,truth,result),6),flush=True)
        out.append(metrics(args,truth,result))
    print(np.mean(out,0),np.max(out,0))
