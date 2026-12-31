import numpy as np

def restore(scan,parents,pooled):
    A=scan['proj']
    inverse=np.linalg.pinv(A.reshape(-1,3))
    shift=scan['start'][0]-A@scan['root'][:3]
    gain=scan['start_r'][0]-np.log(scan['root'][3])
    pos=(pooled['xy']-shift).reshape(-1,10)@inverse.T
    radius=np.exp(np.mean(pooled['logr']-gain[:,None],axis=1)).clip(.1,3.8)
    bend=pooled['bend'].transpose(0,2,1,3).reshape(-1,15,10)@inverse.T
    nodes=np.vstack([scan['root'],np.column_stack((pos,radius[:,-1]))])
    a=nodes[parents[1:]]
    delta=nodes[1:]-a
    lines=a[:,None]+np.linspace(0,1,17)[None,1:-1,None]*delta[:,None]
    long=np.linalg.norm(delta[:,:3],axis=1)>2.5
    lines[long,:,:3]+=bend[long]
    lines[long,:,3]=radius[long,1:-1]
    return nodes,lines
