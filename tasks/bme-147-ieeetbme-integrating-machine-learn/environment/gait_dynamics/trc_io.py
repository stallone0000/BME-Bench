"""TRC motion-capture marker file I/O utilities."""

from __future__ import annotations

import os
import warnings
from typing import Dict, List, Optional

import numpy as np
from numpy.lib.recfunctions import append_fields
from scipy.spatial.transform import Rotation as R


class TRCFile:
    """Plain-text Track-Row-Column (TRC) marker trajectory container."""

    def __init__(self, fpath: Optional[str] = None, **kwargs):
        self.marker_names: List[str] = []
        if fpath is not None:
            self.read_from_file(fpath)
        else:
            for k, v in kwargs.items():
                setattr(self, k, v)

    def read_from_file(self, fpath: str):
        with open(fpath, "r", encoding="utf-8") as f:
            first_line = f.readline().split()
            f.readline()  # metadata header keys
            third_line = f.readline().split()
            fourth_line = f.readline().split()

        self.path = first_line[3] if len(first_line) > 3 else ""
        self.data_rate = float(third_line[0])
        self.camera_rate = float(third_line[1])
        self.num_frames = int(third_line[2])
        self.num_markers = int(third_line[3])
        self.units = third_line[4].strip()
        self.orig_data_rate = float(third_line[5])
        self.orig_data_start_frame = int(third_line[6])
        self.orig_num_frames = int(third_line[7])

        self.marker_names = fourth_line[2:]
        if len(self.marker_names) != self.num_markers:
            warnings.warn(
                f"Header NumMarkers ({self.num_markers}) != actual ({len(self.marker_names)})."
            )
            self.num_markers = len(self.marker_names)

        col_names = ["frame_num", "time"]
        for mark in self.marker_names:
            col_names += [mark + "_tx", mark + "_ty", mark + "_tz"]
        dtype = {
            "names": col_names,
            "formats": ["int"] + ["float64"] * (3 * self.num_markers + 1),
        }
        usecols = list(range(3 * self.num_markers + 2))
        self.data = np.loadtxt(
            fpath, delimiter="\t", skiprows=6, dtype=dtype, usecols=usecols
        )
        if self.data.ndim == 0:
            self.data = np.atleast_1d(self.data)
        self.time = self.data["time"].astype(np.float64)
        self.num_frames = self.time.shape[0]

    def __getitem__(self, key: str) -> np.ndarray:
        return self.marker(key)

    def marker(self, name: str) -> np.ndarray:
        out = np.empty((self.num_frames, 3), dtype=np.float64)
        out[:, 0] = self.data[name + "_tx"]
        out[:, 1] = self.data[name + "_ty"]
        out[:, 2] = self.data[name + "_tz"]
        return out

    def marker_exists(self, name: str) -> bool:
        return name in self.marker_names

    def add_marker(self, name: str, x, y, z):
        self.marker_names.append(name)
        self.num_markers += 1
        if not hasattr(self, "data"):
            self.data = np.array(x, dtype=[(f"{name}_tx", "float64")])
            self.data = append_fields(
                self.data, [f"{name}_ty", f"{name}_tz"], [y, z], usemask=False
            )
        else:
            self.data = append_fields(
                self.data,
                [f"{name}_tx", f"{name}_ty", f"{name}_tz"],
                [x, y, z],
                usemask=False,
            )

    def rotate(self, axis: str, value_deg: float):
        rot = R.from_euler(axis, value_deg, degrees=True)
        for name in self.marker_names:
            arr = self.marker(name)
            arr_rot = rot.apply(arr)
            self.data[name + "_tx"] = arr_rot[:, 0]
            self.data[name + "_ty"] = arr_rot[:, 1]
            self.data[name + "_tz"] = arr_rot[:, 2]


def trc_2_dict(path_file: str, to_meters: bool = True) -> Dict:
    """Load TRC into dict with keys: time, marker_names, units, markers."""
    trc_file = TRCFile(path_file)
    scale = 0.001 if (to_meters and trc_file.units.lower() == "mm") else 1.0
    out = {
        "time": trc_file.time.copy(),
        "marker_names": list(trc_file.marker_names),
        "units": "m" if to_meters else trc_file.units,
        "orig_units": trc_file.units,
        "data_rate": trc_file.data_rate,
        "markers": {},
    }
    for m in trc_file.marker_names:
        out["markers"][m] = trc_file.marker(m) * scale
    return out


def write_trc_file(
    time: np.ndarray,
    mrkdata: np.ndarray,
    mrknames: List[str],
    filepath: str,
    units: str = "m",
) -> str:
    """Write a standard tab-delimited TRC file."""
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    time = np.asarray(time, dtype=float).reshape(-1)
    mrkdata = np.asarray(mrkdata, dtype=float)
    n_frames, n_cols = mrkdata.shape
    n_markers = n_cols // 3
    if len(mrknames) != n_markers:
        raise ValueError(f"mrknames ({len(mrknames)}) != n_markers ({n_markers})")
    dt = np.diff(time)
    dt = dt[np.isfinite(dt) & (dt > 0)]
    f_rate = 1.0 / float(np.median(dt)) if dt.size else 60.0
    units = units.strip().lower()
    if units not in ("m", "mm"):
        raise ValueError("units must be 'm' or 'mm'")
    base = os.path.basename(filepath)
    with open(filepath, "w", encoding="utf-8", newline="\n") as fid:
        fid.write(f"PathFileType\t4\t(X/Y/Z)\t{base}\n")
        fid.write(
            "DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits\t"
            "OrigDataRate\tOrigDataStartFrame\tOrigNumFrames\n"
        )
        fid.write(
            f"{f_rate:.2f}\t{f_rate:.2f}\t{n_frames}\t{n_markers}\t{units}\t"
            f"{f_rate:.2f}\t1\t{n_frames}\n"
        )
        fid.write("Frame#\tTime\t" + "\t\t".join(str(m) for m in mrknames) + "\n")
        fid.write(
            "\t\t"
            + "\t".join(f"X{i}\tY{i}\tZ{i}" for i in range(1, n_markers + 1))
            + "\n"
        )
        fid.write("\n")
        for i in range(n_frames):
            row = "".join(f"\t{val:.6f}" for val in mrkdata[i, :])
            fid.write(f"{i + 1}\t{time[i]:.8f}{row}\n")
    return filepath
