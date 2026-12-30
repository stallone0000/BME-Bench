        return estimate(radar,quiet,kernel,count)

import numpy as np
from scipy.signal import fftconvolve,find_peaks

def estimate(x,q,k,count):
    W = np.linalg.inv(np.linalg.cholesky(np.cov(q)+.01*np.eye(50)))
    x = W@x
    k = W@k
    n = x.shape[1]
    # Dual basis removes orientation dependence from the amplitude profile.
    profiles = []
    for h in k:
        H = h.reshape(2,-1)
        dual = np.linalg.solve(H@H.T,H)[0].reshape(50,-1)
        profiles.append(fftconvolve(x,dual[:,::-1],mode='same',axes=1).sum(0))
    A,B = profiles
    peaks = find_peaks(A,height=.25,distance=7)[0]
    peaks = peaks[(peaks>=96)&(peaks<n-94)]
    delays = np.arange(38,75)
    paired = B[peaks[:,None]+delays]
    secondary = peaks+delays[paired.argmax(1)]
    score = np.log(np.maximum(.01,A[peaks])) + np.log(np.maximum(.01,B[secondary]))
    score -= 3*(np.maximum(0,np.abs((A[peaks]+B[secondary]/.7)/2-1)-.25))**2
    # Viterbi selection under the physical support of mechanical intervals.
    gap = peaks[:,None]-peaks[None,:]
    transitions = np.where((gap>=89)&(gap<=251),-.00003*(gap-165)**2,-np.inf)
    val = np.where(peaks<=159,score,-np.inf)
    path = []
    for _ in range(1,count):
        cost = transitions+val
        path.append(cost.argmax(1))
        val = score+cost.max(1)
    indices = [np.argmax(np.where(peaks>=n-155,val,-np.inf))]
    for prev in path[::-1]:
        indices.append(prev[indices[-1]])
    indices.reverse()
    def fit(t,h):
        # Fit fractional offset and both spatial coefficients on either side.
        best = (np.inf,)
        for j in [t-1,t]:
            segment = x[:,j-32:j+34].ravel()
            left = np.pad(h,((0,0),(0,0),(0,1))).reshape(2,-1)
            right = np.pad(h,((0,0),(0,0),(1,0))).reshape(2,-1)
            M = np.vstack([left,right-left])
            G = M@M.T
            v = M@segment
            u = np.linalg.solve(G,v)
            f = np.clip(u[:2]@u[2:]/max(1e-10,u[:2]@u[:2]),0,1)
            J = np.vstack([np.eye(2),f*np.eye(2)])
            weights = np.linalg.solve(J.T@G@J,J.T@v)
            best = min(best,(-weights@J.T@v,j+f,weights[0],weights[1]))
        return best[1:]
    c,a,u = np.array([fit(t,k[0]) for t in peaks[indices]]).T
    e,b,v = np.array([fit(t,k[1]) for t in secondary[indices]]).T
    # Estimate unpaired echoes by matching pursuit on the residual.
    def deposit(target, t, packet, sign):
        i = int(t)
        f = t-i
        target[:,i-32:i+33] += sign*(1-f)*packet
        target[:,i-31:i+34] += sign*f*packet

    original = x.copy()
    for t,amp,ori in zip(e,b,v):
        deposit(x,t,amp*k[1,0]+ori*k[1,1],-1)
    h = k[0].reshape(2,-1)
    corr = np.array([fftconvolve(x,m[:,::-1],mode='same',axes=1).sum(0)
                     for m in k[0]])
    energy = (corr*np.linalg.solve(h@h.T,corr)).sum(0)
    for t in c:
        start = round(t)+43
        loc = start+np.argmax(energy[start:start+26])
        if energy[loc] < 60:
            continue
        et, amp, ori = fit(loc,k[0])
        if .18 <= amp <= 1.05 and abs(ori) <= 1.25*amp:
            deposit(original,et,amp*k[0,0]+ori*k[0,1],-1)
    x = original
    e,b,v = np.array([fit(t,k[1]) for t in secondary[indices]]).T
    # Smooth the common orientation using a local polynomial fit.
    from scipy.signal import savgol_filter
    p=np.clip(savgol_filter((a*u+b*v)/np.maximum(.01,a*a+b*b),7,2),-1,1)
    def refine(h,loc,angle):
        basis=h[0]+angle*h[1]
        best=(-np.inf,)
        for j in range(round(loc)-1,round(loc)+1):
            xs=x[:,j-32:j+34].ravel()
            M=np.stack([np.pad(basis,((0,0),pad)).ravel() for pad in [(0,1),(1,0)]])
            dot=M@xs
            gram=M@M.T
            weights=np.linalg.solve(gram,dot)
            f=np.clip(weights[1]/max(.01,weights.sum()),0,1)
            w=np.array([1-f,f])
            a=max(.01,(w@dot)/(w@gram@w))
            best=max(best,(2*a*(w@dot)-a*a*(w@gram@w),j+f,a))
        return best[1:]
    c,a=np.array([refine(k[0],j,z) for j,z in zip(c,p)]).T
    e,b=np.array([refine(k[1],j,z) for j,z in zip(e,p)]).T
    return c,e-c,a,b
