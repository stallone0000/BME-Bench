from courses import *
from score import assess
from engine import factors as fw
from engine.optimization import Optimization
fw.Optimization=Optimization
def cal(args,shapes):
 c,S,H,W,res=args
 A=S.toarray()+H@W+res
 mask=S.toarray()>0
 for _ in range(15):
    M=np.where(mask,H@W,A)
    H=np.linalg.qr(M@W.T)[0]
    W=H.T@M
 P,G=banks(c)
 E=A-H@W
 D=np.maximum(0,E)*mask
 for _ in range(35):
    diff=E-D
    D=mask*np.maximum(0,D+.6*((diff@P)@P.T+G@(G.T@diff)+.012*diff))
 return D[mask],H,W
 return np.maximum(0,(A-H@W)[mask]),H,W
def plan(args,shapes):
 c,S,H,W=args
 T=c['transfer']
 b,h,w=c['shape']
 gain=T.sum(0)[::h*w]
 win=np.minimum(1.64,c['windows'][c["step"]])
 q=np.minimum(win,1/gain)
 q+=np.maximum(0,1-gain@q/b)*b*(win-q)/(gain@(win-q))
 tilt=(1-2*j)*(.14+.018*i)
 q=np.minimum(win[:,None],q[:,None]*(1+tilt*np.linspace(-1,1,h)))
 for _ in range(8): q=np.minimum(win[:,None],q*(b/(gain@q)*(1+tilt*np.linspace(-1,1,h))))
 return [q.ravel().repeat(w)*c['rx']/c['fractions']]
for i in range(6):
 for j in range(2):
    vals,bad=assess(*course(i,j),cal,plan,fw)
    print(i,j,np.round(vals,6),bad)
