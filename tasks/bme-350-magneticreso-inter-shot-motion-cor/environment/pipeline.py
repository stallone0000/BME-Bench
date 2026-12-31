import numpy as np
from scipy.spatial.transform import Rotation
from mrtk.math.rigid_transform import RigidTransform
from mrtk.recon.mrop import SenseOP, MotionCompensatedSenseOP
from mrtk.recon.mr3d import ASL


def pull(shape, state):
    center = (np.array(shape) - 1) / 2
    matrix = np.eye(4)
    rotation = Rotation.from_rotvec(state[:3]).as_matrix().T
    matrix[:3, :3] = rotation
    matrix[:3, 3] = center - rotation @ (center + state[3:6])
    return RigidTransform(matrix)


def process(maps, mask, condition, sigma, kspace):
    shape = maps.shape[1:]
    size = (*maps.shape, len(condition))
    op = SenseOP(mask[None], maps, size)
    rhs = op.adj(kspace.reshape(op.flattened_ksp_size)).reshape(size[1:])
    study = ASL(maps.copy(), mask.copy(), condition.copy(), float(sigma))
    images, state = study.reconstruct(rhs)
    for x, dims in ((images, (2, *shape)), (state, (len(condition), 10))):
        assert isinstance(x, np.ndarray) and x.shape == dims
        assert x.dtype == np.float64 and np.isfinite(x).all()
    predicted = np.empty_like(kspace)
    grid = np.indices(shape).reshape(3, -1).T - (np.array(shape) - 1) / 2
    for c in (0, 1):
        select = condition == c
        poses = state[select]
        field = poses[:, 6] + grid @ poses[:, 7:].T
        adjusted = maps[..., None] * np.exp(1j * field.reshape(*shape, -1))
        model = MotionCompensatedSenseOP(mask[None, ..., select], adjusted,
                                        [pull(shape, p) for p in poses], adjusted.shape)
        predicted[..., select] = model.fwd(images[c].ravel()).reshape(adjusted.shape)
    return images, state, predicted
