# SPDX-FileCopyrightText: 2022 Division of Intelligent Medical Systems, DKFZ
# SPDX-License-Identifier: MIT

from pathlib import Path

import numpy as np


def tivita_wavelengths() -> np.array:
    return np.linspace(500, 1000, 100)


def read_tivita_hsi(path: Path, normalization: int | None = None) -> np.ndarray:
    assert path.exists() and path.is_file(), f"Data cube {path} does not exist or is not a file"

    shape = np.fromfile(path, dtype=">i", count=3)  # Read shape of HSI cube
    cube = np.fromfile(
        path, dtype=">f", offset=12
    )  # Read 1D array in big-endian binary format and ignore first 12 bytes which encode the shape
    cube = cube.reshape(*shape)  # Reshape to data cube
    cube = np.flip(cube, axis=1)  # Flip y-axis to match RGB image coordinates

    cube = np.swapaxes(cube, 0, 1)  # Consistent image shape (height, width)
    cube = cube.astype(np.float32)  # Consistently convert to little-endian

    if normalization is not None:
        cube = cube / np.linalg.norm(cube, ord=normalization, axis=2, keepdims=True)
        cube = np.nan_to_num(cube, copy=False)

    return cube


def read_tivita_dark(path: Path) -> np.ndarray:
    assert path.exists() and path.is_file(), f"The path {path} does not exist or is not a file"

    shape = np.fromfile(path, dtype=">i", count=2)
    dark = np.fromfile(path, dtype=">d", offset=8)
    dark = dark.reshape(*shape)
    dark = dark.astype(np.float64)  # Consistently convert to little-endian

    return dark
