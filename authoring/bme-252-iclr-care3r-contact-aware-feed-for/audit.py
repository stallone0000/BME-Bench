import numpy as np
from phantom import plane,scene,surface
from prepare import distance_targets
max_error=0
for m in range(12):
    c,(gap,normal,blade)=scene([733,m,0],m)
    v,u=np.indices((80,96))
    b=np.random.default_rng(m).uniform(-.4,.4,(64,6))
    b[:,0]+=36
    b[:,1:3]*=5
    ref,nh,k=plane(c,b)
    for i,(x,y) in enumerate(c['tip']):
        z=surface(b[i:i+1],(u-x)/16,(v-y)/16)
        a=dict(tissue_mask=np.ones(8), d_side_valid=c['ranges'][i]>0,
               tissue_uv_left=c['anchors'][i],tip_uv_left=(x,y),
               d_side_mm=c['ranges'][i],contact_state=0,tip_valid=True)
        r=distance_targets(a,z,c['mask'][i],frame=i)
        max_error=max(max_error,abs(ref[i]-r['intercept']),abs(k[i]-r['projection']),
                      np.max(abs(nh[i]-r['normal'])))
assert max_error < 1e-10
print("768 independent plane checks, maximum absolute difference",max_error)
