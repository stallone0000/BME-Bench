import sys
sys.path.insert(0,'/tests')
import verify as v
import numpy as np
xy = np.array([[0.,0.,0.],[6.,0.,0.],[6.,4.,0.],[0.,4.,0.]])
tri = np.array([[0,1,2],[0,2,3]])
for a,b in [(1.,1.),(.7,.8),(.88,1.21),(1.3,1.2)]:
    rotation=np.array([[0.,0.,1.],[1.,0.,0.],[0.,1.,0.]])
    y=(xy*[a,b,1.])@rotation+[2.,-3.,1.7]
    area,principal=v.strain(xy,y,tri)
    np.testing.assert_allclose(area,a*b-1,atol=1.e-13)
    np.testing.assert_allclose(principal,.5*(max(a,b)**2-1),atol=1.e-13)
assert v.simple_boundary(xy,tri)
assert not v.simple_boundary(xy[[0,1,3,2]],tri)
for seed in [67091,2460931,71824063]:
    ranges=[]
    for i in range(12):
        for j in range(10):
            data,y=v.generate(seed,i,j)
            x,f=data['md'],data['faces']
            assert v.simple_boundary(x,f) and v.simple_boundary(y,f)
            ref=v.crosses(x,f)[:,2]
            assert ref.min()>0.
            ratio=v.crosses(y,f)[:,2]/ref
            ranges.append([ratio.min(),ratio.max()])
    print(seed,'range of projected area ratios',np.min(ranges),np.max(ranges))
    assert np.min(ranges)>.50 and np.max(ranges)<1.80
