from src.MasterClass import instrument
from src.MotionPlanners.SamplingBased.SamplingNoCluster import backwards
from scipy.spatial.transform import Rotation
import numpy as np
rng=np.random.default_rng(1711)
robot=instrument()
q=rng.uniform(-1,1,(128,6))
q[:2]=0
p=rng.uniform(-300,300,(128,3))
r=Rotation.random(128,random_state=rng).as_matrix()
cloud,base=backwards(q,p,r)
errors=[]
for i in range(len(q)):
    x,B=robot.compute_base_pose_for_tip_pose(3*q[i],p[i],r[i])
    _,P,T=robot.forward_kinematics_from_base(3*q[i],x,B)
    P=np.vstack((P[:16],P[17:33],P[34:]))
    errors.append([np.max(abs(P[::-1]-cloud[i])),np.max(abs(B-base[i])),np.max(abs(T[:3,3]-p[i]))])
print(np.max(errors,axis=0))
assert np.max(errors)<1e-9
