import numpy as np
from scene.gaussian_model import GaussianModel
from gaussian_renderer import prepare, project


def reconstruct(scan):
    model = GaussianModel(scan)
    state = prepare(scan, *project(model, scan['camera'], scan['image'].shape[-1]))
    return model.fit(state)
