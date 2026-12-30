a,b,t,q=z.transpose(2,4,0,1,3)
u,v=q
u=(u-u.mean(1,keepdims=True))/np.maximum(u.std(1,keepdims=True),.05)
w=1/(1+np.exp(u))
def f(a,b):
 return np.stack([a*w,b*w],-1)
z=np.stack([f(*a),f(*b),f(*t),np.stack(q,-1)],2)
