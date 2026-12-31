from probe import *
from acquisition import synchronize
import phantom_gen
_,Q,k,shot,sigma=generate_exam(14,0)
for s in range(5):
    m=synchronize(k[:,s],shot[:,s],sigma)
    q=np.load('/cache/14.npz')
    print(s,np.sqrt(np.mean((q['a'][s]-Q[s*4])**2,axis=(1,2))).round(4))
    for r in range(2):
        for i in range(1,4):
            v=shot[r,s]==i
            ft=np.fft.fft2(Q[s*4],norm='ortho')
            p=k[r,s][:,v]*ft[:,v].conj()
            f=np.fft.fftfreq(64)
            dy,dx=m[:,i+3*r].T
            loss=np.abs(k[r,s][:,v]*np.exp(2j*np.pi*(dy[:,None,None]*f[v,None]+dx[:,None,None]*f))-ft[:,v])
            if np.mean(loss)>.06:print(r,i,loss.mean(),dy.round(2),dx.round(2))
s=2
from acquisition import combine
a=combine(k[:,s],shot[:,s],sigma,synchronize(k[:,s],shot[:,s],sigma))
e=abs(np.fft.fft2(a-Q[s*4],norm='ortho'))
for i in np.argwhere(e>.5):
 t,y,x=i
 print(i,e[t,y,x],np.abs(k[:,s,t,y,x]),np.abs(k[:,s,t,-y,-x]))
