"""Interface between component analysis and cyclic contour reconstruction."""
from pathlib import Path
import numpy as np
from scipy import ndimage
from component import ComponentRefiner

N = 72


def inspect_frame(model, image, labels, confidence):
    _, report = model.refine(
        labels[None], image=image[None],
        label_targets={1: "left ventricle", 2: "myocardium"},
        probabilities={k: confidence[k-1][None] for k in (1, 2)})
    parts = {1: [], 2: []}
    for k in parts:
        ids, count = ndimage.label(labels == k, np.ones((3, 3), bool))
        centers = ndimage.center_of_mass(labels == k, ids, np.arange(1, count+1))
        for item in report["components"]:
            if item["label_id"] == k:
                component = item["component"]
                parts[k].append(dict(component=component, center=centers[component-1],
                                     size=item["size"], log_score=item["log_score"],
                                     keep=item["keep"]))
    return tuple((c, min(parts[2], key=lambda w: np.linalg.norm(
        np.subtract(c["center"], w["center"])))) for c in parts[1])


def reconstruct(image, labels, confidence, spacing, dt, mixing, depth):
    model = ComponentRefiner.from_file(Path(__file__).with_name("cardiac.json"), "MRI-Cardiac")
    model.mixing = mixing
    model.depth = depth
    frames = tuple(inspect_frame(model, *f) for f in zip(image, labels, confidence))
    lookup = tuple(tuple(pair[0]["center"] for pair in row) for row in frames)
    index = model.associate(frames, spacing, dt)
    if not (isinstance(index, np.ndarray) and index.dtype.kind in "iu"
            and index.shape == (len(image),)
            and all(0 <= int(j) < len(row) for row, j in zip(lookup, index))):
        raise ValueError("invalid track")
    centers = np.array([row[j] for row, j in zip(lookup, index)])
    radii = model.delineate(image, labels, confidence, centers.copy(), spacing, dt)
    if not (isinstance(radii, np.ndarray) and radii.shape == (len(image), 2, N)
            and radii.dtype in (np.float32, np.float64) and np.isfinite(radii).all()):
        raise ValueError("invalid radii")
    return centers, radii.astype(np.float64)
