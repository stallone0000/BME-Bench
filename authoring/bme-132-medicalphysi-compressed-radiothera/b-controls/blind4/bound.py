from phantom import course
import numpy as np, cvxpy as cp
c,A,T=course('alternating',1)
b,h,w=c['shape']
F=len(T)
tar=A[c['region']==0]
x=cp.Variable((F,A.shape[1]),nonneg=True)
conditions=[x<=c['cap']*F/c['rx']]
ys=[]
for t in range(F):
 rows=cp.reshape(x[t],(b*h,w),order='C')
 conditions+=[rows[:,0]+cp.sum(cp.pos(cp.diff(rows,axis=1)),axis=1)<=c['windows'][t].repeat(h)+1e-7]
 ys.append((tar@T[t])@x[t])
Y=cp.vstack(ys)
avg=cp.sum(Y,axis=0)/F
cen=Y-cp.reshape(cp.sum(Y,axis=1)/len(tar),(F,1),order='C')@np.ones((1,len(tar)))
obj=(cp.sum_squares(avg-1)+.05*cp.sum_squares(cen)/F+.002*cp.sum_squares(Y-1)/F)/len(tar)
p=cp.Problem(cp.Minimize(obj),conditions)
print(np.sqrt(p.solve(solver='CLARABEL')),p.status,flush=True)
print(c['windows'],np.mean(Y.value,axis=1))
