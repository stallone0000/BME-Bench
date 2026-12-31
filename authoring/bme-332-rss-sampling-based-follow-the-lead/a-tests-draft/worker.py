import sys
import numpy as np
sys.path.insert(0, '/workspace')
from src.MasterClass import instrument, Controller
from src.MotionPlanners.SamplingBased.SamplingNoCluster import SamplingNoCluster

with np.load(sys.argv[1], allow_pickle=False) as data:
    for i in range(12):
        case = tuple(data[f'{i}_{k}'] for k in range(6))
        robot = instrument()
        q, r = SamplingNoCluster(robot).follow_path(*case)
        nominal, _, _ = Controller().expand(case[0], q, r)
        u = robot.drive(nominal, *case[2:])
        for j,x in enumerate((q,r,u)):
            np.save(f'{sys.argv[2]}/{i}_{j}.npy', x, allow_pickle=False)
