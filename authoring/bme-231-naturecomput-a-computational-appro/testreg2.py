s=open('align2.py').read().split(' U=A.sum')[0].replace('(.10,.07,.055,.04,.025,0)','(0.,)').replace('192,68','32,68')
exec(s)
import time
_PERM=perm
for nstarts in (8,24,48):
 exec(open('registration.py').read().replace('starts = 32','starts = '+str(nstarts)))
 now=time.time()
 pred,f,c=_register(A.reshape(b,n,k),Z.reshape(b,n,5))
 print(nstarts, (pred==true).mean(),(pred==true).mean((1,2)),time.time()-now)
