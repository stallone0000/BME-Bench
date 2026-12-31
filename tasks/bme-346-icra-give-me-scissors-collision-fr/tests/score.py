import numpy as np
from functions.arm import frames, BALL, RADII, DT
from functions.collision_optimizer import CollisionOptimizeSolver, BoundsCalculator

def dot(x,y):
    return (x*y).sum(-1)

def segment(a,b,c,d):
    # Four boundary optima plus the feasible free optimum.
    u,v,w=b-a,d-c,a-c
    A,B,C,D,E=dot(u,u),dot(u,v),dot(v,v),dot(u,w),dot(v,w)
    den=A*C-B*B
    s=(B*E-C*D)/np.maximum(den,1e-30)
    t=(A*E-B*D)/np.maximum(den,1e-30)
    def f(x,y):
        z=w+np.asarray(x)[...,None]*u-np.asarray(y)[...,None]*v
        return dot(z,z)
    interior=np.where((den>1e-20)&(s>=0)&(s<=1)&(t>=0)&(t<=1),f(s,t),np.inf)
    return np.sqrt(np.minimum.reduce([interior,f(0,(E/C).clip(0,1)),f(1,((E+B)/C).clip(0,1)),
                                      f((-D/A).clip(0,1),0),f(((B-D)/A).clip(0,1),1)]))

def gaps(p,truth):
    a,b=p[:,:,:-1],p[:,:,1:]
    selfgap=segment(a[:,0,:,None],b[:,0,:,None],a[:,1,None],b[:,1,None])-RADII-RADII[:,None]
    v=b-a
    w=truth[:,None,None,:,:]-a[:,:,:,None,:]
    h=(dot(w,v[:,:,:,None])/dot(v,v)[...,None]).clip(0,1)
    env=np.linalg.norm(w-v[:,:,:,None]*h[...,None],axis=-1)-RADII[:,None]-BALL
    return np.column_stack([selfgap.min((1,2)),env.min((2,3))])

def cost(q,ref):
    p,axes,origins=frames(q[:-1])
    goal=frames(ref[1:])[0][:,:,-1]
    J=np.cross(axes,p[:,:,-1,None]-origins).swapaxes(-1,-2)
    solver=CollisionOptimizeSolver()
    values=[]
    for k,x in enumerate(np.diff(q,axis=0)):
        solver.Current_state=q[k]
        solver.reference_joint=ref[k+1]
        solver.set_target(J[k],goal[k]-p[k,:,-1])
        values.append(solver.objective_function(x))
    return np.sqrt(np.mean(values))

def evaluate(ref,truth,c,q):
    b=BoundsCalculator(DT*1000)
    x=q.reshape(-1,2,7)
    checks=[np.max(np.abs(q[[0,-1]]-ref[[0,-1]])),
            np.max(x-b.joint_max_position),np.max(b.joint_min_position-x),
            np.max(abs(np.diff(x,axis=0))-b.vel_limit),np.max(abs(np.diff(x,2,axis=0))-b.acc_limit)]
    p=frames(q)[0]
    g=gaps(p,truth)
    tcp=p[:,:,-1]
    def rms(x):
        return np.sqrt(np.mean(dot(x,x)))
    m=[1000*np.mean(np.linalg.norm(c-truth,axis=-1)),1000*rms(tcp-frames(ref)[0][:,:,-1]),
       rms(np.diff(tcp,2,axis=0))/DT**2,cost(q,ref),1000*np.sqrt(np.mean(np.maximum(0,.1-g)**2))]
    def dense(z):
        shape=(-1,)+(1,)*(z.ndim-1)
        s=np.arange(4).reshape(shape)/4
        rows=z[:-1,None]+np.diff(z,axis=0)[:,None]*s
        return np.concatenate([rows.reshape((-1,)+z.shape[1:]),z[-1:]])
    g=gaps(frames(dense(q))[0],dense(truth))
    return np.array(m),g.min(0),max(checks)
