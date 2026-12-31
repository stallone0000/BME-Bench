import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from scipy.linalg import solve



def backwards(q, tip, frames):
    """Batch equivalent of the segment model in distal-to-proximal order."""
    p, R = tip, frames
    samples = [p[...,None,:]]
    t = np.arange(1,17)/16
    for i in (4,2,0):
        bend = q[...,i:i+2]
        theta = np.linalg.norm(bend,axis=-1)[...,None]*t
        radial = t**2*.5*np.sinc(theta/(2*np.pi))**2
        axial = -t*np.sinc(theta/np.pi)
        local = np.concatenate([bend[...,None,:]*radial[...,None],axial[...,None]],-1)
        curve = p[...,None,:]+62.5*(local@R.swapaxes(-2,-1))
        samples.append(curve)
        p = curve[...,-1,:]
        x,y = np.moveaxis(bend,-1,0)
        w = np.stack([y,-x,x*0],-1)
        R = R@Rotation.from_rotvec(w.reshape(-1,3)).as_matrix().reshape(R.shape)
    return np.concatenate(samples,-2),R


def normed(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True)


class SamplingNoCluster:
    def __init__(self, robot):
        self.robot = robot

    def follow_path(self, waypoints, initial, load, excitation, sensors, preload):
        n = len(waypoints)
        m = 4*n-3
        W = np.stack([np.interp(np.arange(m),np.arange(n)*4,a) for a in np.eye(n)],1)
        target = W@waypoints
        chords = np.diff(target,axis=0)
        tangent = normed(np.vstack([chords[0],chords[:-1]+chords[1:],chords[-1]]))
        frames = [initial]
        for z in tangent[4::4]:
            old = frames[-1]
            axis = np.cross(old[:,2],z)
            turn = np.arctan2(np.linalg.norm(axis),old[:,2]@z)
            frames.append(Rotation.from_rotvec(axis*np.sinc(turn/np.pi)**-1).as_matrix()@old)
        r = np.array(frames)
        q = np.zeros((n,6))
        # Explore a library of arc configurations in transported tip frames.
        # Rank active portions only, with a small change penalty.
        from scipy.stats import qmc
        library = qmc.Halton(6,scramble=True,seed=37).random(1024)*2.2-1.1
        library = np.vstack((np.zeros((1,6)),library))
        local, _ = backwards(library, np.zeros((len(library),3)),
                             np.tile(np.eye(3),(len(library),1,1)))
        for waypoint_index in range(1,n):
            end = 4*waypoint_index
            track = target[end::-1]
            active = local[:,:end+1]@r[waypoint_index].T+track[0]
            mismatch = np.mean(np.sum((active-track)**2,axis=2),axis=1)
            score = mismatch+16*np.sum((library-q[waypoint_index-1])**2,axis=1)
            q[waypoint_index] = library[score.argmin()]
        time, depth = np.tril_indices(m)
        goal = target[time-depth]
        weights = 1/np.sqrt(time[:,None]+1)
        # Color alternating knots for simultaneous differentiation of
        # independent interpolation intervals. Each tick sees two knots.
        jac_map = np.zeros((m,18,(n-1)*9))
        for k in range(1,n):
            col = (k%2)*9
            jac_map[W[:,k]>0, col:col+9, (k-1)*9:k*9] = np.eye(9)
        eps = 2.e-6
        variation = eps*np.eye(18).reshape(18,2,9)[:,np.arange(n)%2]
        variation[:,0] = 0
        variation = np.concatenate([np.zeros((1,n,9)),variation])
        deltas = Rotation.from_rotvec(variation[:,:,6:].reshape(-1,3)).as_matrix().reshape(-1,n,3,3)

        def residuals(q, r):
            dense = W@(q+variation[:,:,:6])
            rotations = deltas@r
            left = rotations[:,:-1]
            relative = left.swapaxes(2,3)@rotations[:,1:]
            vec = Rotation.from_matrix(relative.reshape(-1,3,3)).as_rotvec().reshape(-1,n-1,1,3)
            increments = vec*(np.arange(4)/4)[None,None,:,None]
            turn = Rotation.from_rotvec(increments.reshape(-1,3)).as_matrix().reshape(-1,n-1,4,3,3)
            interp = (left[:,:,None]@turn).reshape(-1,m-1,3,3)
            interp = np.concatenate([interp,rotations[:,-1:]],1)
            cloud,base = backwards(dense, target[None].repeat(len(dense),axis=0), interp)
            # Local errors, tool attitude, motor effort, and base motion
            return (cloud[:,time,depth]-goal)*weights, (interp[:,:,:,2]-tangent)*18, dense*11, np.concatenate(
                [cloud[:,:,-1],42.426*base.reshape(len(dense),m,9)],axis=2)*.85

        for it in range(11):
            blocks = []
            for block,order in zip(residuals(q,r),(0,0,1,2)):
                D = ((block[1:]-block[0])/eps).transpose(1,2,0)
                jac = D@(jac_map[time] if block.shape[1]==len(time) else jac_map)
                err = block[0]
                if order:
                    jac = np.diff(jac,n=order,axis=0)
                    err = np.diff(err,n=order,axis=0)
                blocks.append(np.c_[jac.reshape(-1,9*n-9),err.ravel()])
            mat = np.vstack(blocks)
            gram = mat.T@mat
            damping = max(.05,3*(.4**it))
            step = solve(gram[:-1,:-1]+damping*np.eye(9*n-9), -gram[:-1,-1],
                         assume_a='pos').reshape(n-1,9)
            q[1:] += step[:,:6]
            r[1:] = Rotation.from_rotvec(step[:,6:]).as_matrix()@r[1:]
            if abs(step).max()<2.e-5:
                break
        return q,r
