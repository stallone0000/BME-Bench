from engine.factors import *
from courses import course
import sys
for k in map(int,sys.argv[1:]):
 c,A,_=course(k)
 S,H,W=split(A,c['threshold_perc'],c['rank'])
 S.data,H,W=calibrate(c,S,H,W,A-S.toarray()-H@W)
 P,G=banks(c)
 E=A-S.toarray()-H@W
 norm=np.linalg.norm
 print(k,norm(E)/norm(A),norm(E@P)/norm(A@P),norm(G.T@E)/norm(G.T@A),flush=True)
