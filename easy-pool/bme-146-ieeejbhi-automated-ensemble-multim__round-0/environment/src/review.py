"""Fixed review interface. Inputs and outputs use CPU binary64."""
import numpy as np
import torch
from src.ensemble import search_weights, reduce_panel
from src.interpretability_vision import explain
from src.panel import Panel, Camera


def restore(state):
    cameras = [Camera(torch.from_numpy(state[key + ".filters"]),
                      torch.from_numpy(state[key + ".offsets"]))
               for key in ("fixed", "joint.imaging_model")]
    panel = Panel(*cameras)
    panel.load_state_dict({k: torch.from_numpy(v) for k, v in state.items()})
    return panel


def review(panel, val_preds, labels, image, chart, regions, mass, k):
    weights = search_weights(val_preds, labels)
    preds = panel.predict(image, chart).numpy()
    prob = np.average(preds, weights=weights, axis=0)
    attr = explain(panel, weights, image, chart, regions)
    w = reduce_panel(prob, attr, mass, k)
    return weights, prob, attr, w
