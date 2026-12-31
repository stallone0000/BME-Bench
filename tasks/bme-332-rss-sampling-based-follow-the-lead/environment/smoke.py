import numpy as np
from src.MasterClass import instrument, Controller
from src.MotionPlanners.SamplingBased.SamplingNoCluster import SamplingNoCluster


def run(case):
    robot = instrument()
    path, initial, load, excitation, sensors, preload = case
    q, rot = SamplingNoCluster(robot).follow_path(*case)
    dense, _, _ = Controller().expand(path, q, rot)
    u = robot.drive(dense, load, excitation, sensors, preload)
    return q, rot, u


if __name__ == '__main__':
    path = np.zeros((3, 3))
    path[:, 2] = np.arange(3)*15.625
    excitation = np.zeros((12, 6))
    case = path, np.eye(3), np.zeros(9), excitation, excitation.copy(), np.zeros(12)
    for x, dims in zip(run(case), [(3, 6), (3, 3, 3), (9, 6)]):
        assert x.shape == dims and np.isfinite(x).all()
    print('Interface OK')
