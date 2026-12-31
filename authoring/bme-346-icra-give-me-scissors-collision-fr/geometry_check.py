import numpy as np
from pathlib import Path
from xml.etree import ElementTree as ET
from scipy.spatial.transform import Rotation
from scipy.optimize import lsq_linear
from score import segment
from functions.arm import frames,BASE
u=Path('upstream-repo/models/franka_urdf/fr3.urdf')
doc=ET.parse(u)
rng=np.random.default_rng(500)
q=rng.uniform(-2.,2.,(24,14))
p,ax,orig=frames(q)
mx=0
for k,row in enumerate(q):
    for arm,joints in enumerate(row.reshape(2,7)):
        T=BASE[arm].copy()
        observed=[T[:3,3].copy()]
        for j,name in enumerate([f'fr3_joint{i}' for i in range(1,9)]+['fr3_hand_joint','fr3_hand_tcp_joint']):
            origin=doc.find(f".//joint[@name='{name}']/origin")
            A=np.eye(4)
            A[:3,:3]=Rotation.from_euler('xyz',list(map(float,origin.get('rpy').split()))).as_matrix()
            A[:3,3]=np.fromstring(origin.get('xyz'),sep=' ')
            T=T@A
            if j<7:
                T[:3,:3]=T[:3,:3]@Rotation.from_euler('z',joints[j]).as_matrix()
            if j in (0,2,3,4,6,7,9): observed.append(T[:3,3].copy())
        mx=max(mx,np.max(abs(p[k,arm]-observed)))
print('URDF max abs m',mx)
assert mx<1e-13
A,B,C,D=rng.normal(size=(4,400,3))
D[:10]=C[:10]+(B[:10]-A[:10])
check=[np.linalg.norm(lsq_linear(np.column_stack((b-a,c-d)),c-a,bounds=(0,1),method='bvls').fun) for a,b,c,d in zip(A,B,C,D)]
err=abs(segment(A,B,C,D)-check)
print('Segment max abs m',err.max())
assert err.max()<1e-12
