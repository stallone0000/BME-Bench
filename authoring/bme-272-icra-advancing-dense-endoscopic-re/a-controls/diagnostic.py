import numpy as np
from synth_endoscope import generate_burst, REGIMES
from engine import reconstruct
from run_grader import score_burst
from scipy.spatial.transform import Rotation
children = np.random.SeedSequence(4041149824427451828).spawn(13)
for idx in [8]:
    for j, ss in enumerate(children[idx].spawn(7)):
        b=generate_burst(REGIMES[idx], int(ss.generate_state(1)[0]))
        pose,z,c = reconstruct(*[b[k] for k in ('depth_obs','rgb_obs','K','prior')])
        sc,_ = score_burst(pose,z,c,b)
        diff=np.abs(c-b['rgb_gt'])[6:-6,6:-6].mean(2)
        angles = np.degrees(Rotation.from_matrix(pose[:,:3,:3]@b['poses_gt'][:,:3,:3].transpose(0,2,1)).magnitude())
        print(idx+1,j, 'position,rot,color,max rgb, max angle, last angle',*["%.6f"%v for v in (sc['position_mm'],sc['rotation_deg'],sc['color'],diff.max(),angles.max(),angles[-1])])
