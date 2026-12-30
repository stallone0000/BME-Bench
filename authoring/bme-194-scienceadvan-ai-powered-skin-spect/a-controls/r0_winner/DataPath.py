# SPDX-FileCopyrightText: 2022 Division of Intelligent Medical Systems, DKFZ
# SPDX-License-Identifier: MIT
from dataclasses import dataclass

import numpy as np

from hsi import read_tivita_dark, read_tivita_hsi


@dataclass
class CalibrationFiles:
    white_image: np.ndarray
    dark_image: np.ndarray


class DataPath:
    def __init__(self, directory):
        self.raw = read_tivita_hsi(directory / 'scan.dat')
        self.calibration = CalibrationFiles(
            read_tivita_hsi(directory / 'white.dat'),
            read_tivita_dark(directory / 'dark.dpic')[:, None, :],
        )
        with np.load(directory / 'optics.npz', allow_pickle=False) as f:
            self.optics = dict(f)

    def read_cube_raw(self, cube, calibration_original):
        return cube * calibration_original.white_image + calibration_original.dark_image

    def compute_oversaturation_mask(self, threshold=1000):
        cube_raw = self.raw
        return np.any(cube_raw > threshold, axis=-1)

    def estimate_gain(self):
        """Return one positive relative illumination spectrum per scan column."""
        from reconstruction import estimate_illumination, initialize_reconstruction

        gain, uncertainty = estimate_illumination(self.optics)
        gain, self._initial_reconstruction = initialize_reconstruction(self, gain, uncertainty)
        return gain

    def read_cube(self):
        gain = self.estimate_gain()
        cal = self.calibration
        mixed = (self.raw - cal.dark_image) / (cal.white_image * gain[None])
        return mixed, gain
