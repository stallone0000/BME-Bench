import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from DataPath import DataPath
from run_parameter_images import ParameterImages


def main(directory):
    for folder in sorted(directory.glob("sample-*")):
        path = DataPath(folder)
        gain, coeff = ParameterImages([path]).compute(0)
        for value, name, shape in (
            (gain, "gain", path.raw.shape[1:]),
            (coeff, "coeff", (*path.raw.shape[:2], 5)),
        ):
            assert value.shape == shape and value.dtype.kind == "f"
            np.asarray(value, dtype="<f8").tofile(folder / name)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
