import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from panel.ot import Transport


def predict(src, dest):
    with np.load(src, allow_pickle=False) as f:
        plate = dict(f)
    field = Transport(plate).fit_distance_function(plate)
    if type(field) is not np.ndarray or field.dtype != np.float64:
        raise TypeError("expected a float64 array")
    np.save(dest, field, allow_pickle=False)


if __name__ == '__main__':
    for src, dest in zip(sys.argv[1::2], sys.argv[2::2], strict=True):
        predict(src, dest)
