from probe import *
import flow
d=np.load('/cache/5.npz')
a=d['a']
for i in [2,3]:
    f=flow.flow(a[i,3],a[i+1,3],21,4)
    print(f[35,:10,0])
for x in d['Q'][8:,3,35,:10]: print(x.round(3))
print(flow.predict(a)[9:,3,35,:10])
