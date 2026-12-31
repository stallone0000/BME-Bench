"""Isolated cascade probe verifying full Reconstruction() execution and operator call counts."""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback

import numpy as np
import torch


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--input-npz", required=True)
    parser.add_argument("--output-npz", required=True)
    parser.add_argument("--result-json", required=True)
    args = parser.parse_args()

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    sys.path.insert(0, args.workspace)
    os.chdir(args.workspace)

    counts = {"features": 0, "maps": 0, "volumes": 0}
    report: dict = {"status": "error", "counts": counts}

    try:
        import instrument  # noqa: E402

        orig_features = instrument.features
        orig_maps = instrument.maps
        orig_volumes = instrument.volumes

        def wrapped_features(*a, **kw):
            counts["features"] += 1
            return orig_features(*a, **kw)

        def wrapped_maps(*a, **kw):
            counts["maps"] += 1
            return orig_maps(*a, **kw)

        def wrapped_volumes(*a, **kw):
            counts["volumes"] += 1
            return orig_volumes(*a, **kw)

        instrument.features = wrapped_features
        instrument.maps = wrapped_maps
        instrument.volumes = wrapped_volumes

        import model  # noqa: E402

        data = np.load(args.input_npz)
        power = data["power"].copy()
        lead = data["lead"].copy()
        spectra = data["spectra"].copy()
        atlas = data["atlas"].copy()
        mask = data["mask"].copy()
        paired = data["paired"].copy()
        for arr in (power, lead, spectra, atlas, mask, paired):
            arr.setflags(write=False)

        recon = model.Reconstruction()
        res = recon(power, lead, spectra, atlas, mask, paired)
        if not (isinstance(res, tuple) and len(res) == 3):
            raise TypeError(f"Expected 3-tuple from Reconstruction(), got {type(res).__name__}")
        activity, coeff, volume = res

        for name, arr in (("activity", activity), ("coeff", coeff), ("volume", volume)):
            if not isinstance(arr, np.ndarray):
                raise TypeError(f"{name} must be numpy.ndarray, got {type(arr).__name__}")
            if arr.dtype not in (np.float32, np.float64):
                raise TypeError(f"{name} dtype must be float32/float64, got {arr.dtype}")

        np.savez(
            args.output_npz,
            activity=np.asarray(activity, dtype=np.float64),
            coeff=np.asarray(coeff, dtype=np.float64),
            volume=np.asarray(volume, dtype=np.float64),
        )
        report = {
            "status": "ok",
            "counts": counts,
            "dtypes": {
                "activity": str(activity.dtype),
                "coeff": str(coeff.dtype),
                "volume": str(volume.dtype),
            },
            "shapes": {
                "activity": list(activity.shape),
                "coeff": list(coeff.shape),
                "volume": list(volume.shape),
            },
        }
    except Exception as exc:
        report = {
            "status": "error",
            "counts": counts,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }

    with open(args.result_json, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
