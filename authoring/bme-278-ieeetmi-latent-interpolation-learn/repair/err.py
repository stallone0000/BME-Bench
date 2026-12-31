from probe import *
import flow
for j in (5,1,10,7,11,9):
    d=np.load('/cache/%s.npz'%j)
    truth=d['Q'][np.arange(17)%4!=0]
    p=flow.predict(d['a'])
    e=(p-truth)**2
    print(j,np.sqrt(e.mean((1,2,3))).round(4),np.unravel_index(np.argmax(e),e.shape))
    if j==5:print(np.sqrt(e.mean((0,1)).reshape(8,8,8,8).mean((1,3))*1e6).astype(int))
