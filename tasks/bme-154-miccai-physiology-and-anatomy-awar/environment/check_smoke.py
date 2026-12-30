#!/usr/bin/env python3
"""Minimal public sanity smoke check (schema, interfaces, and basic forward/inverse checks only)."""

import json
import os
import subprocess
import sys
import tempfile
import numpy as np

from cardiac_dt.inference.anatomical_metrics import (
    check_bz_halo_consistency,
    compute_anatomical_penalties,
    compute_dice_scores,
)
from cardiac_dt.simulation.utils import load_mesh_npz

REQUIRED_EP_KEYS = {
    "cv_scale",
    "apd_max",
    "apd_min",
    "g_tm",
    "apd_bz_ratio",
    "dt_shift_ms",
    "elec_dz_cm",
    "global_gain",
}


def main():
    smoke_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "smoke_data")
    cases = ["case_smoke_00_healthy", "case_smoke_01_anterior"]

    with tempfile.TemporaryDirectory() as tmpdir:
        # 1. Forward CLI sanity check on smoke_01
        c1 = os.path.join(smoke_root, "case_smoke_01_anterior")
        fwd_out = os.path.join(tmpdir, "fwd_01")
        subprocess.run(
            [
                sys.executable,
                "/workspace/cli.py",
                "forward",
                "--case-dir",
                c1,
                "--scar-mask",
                os.path.join(c1, "ref_scar_mask.npy"),
                "--params-json",
                os.path.join(c1, "ref_ep_params.json"),
                "--out-dir",
                fwd_out,
            ],
            check=True,
        )
        lat = np.load(os.path.join(fwd_out, "lat.npy"))
        apd = np.load(os.path.join(fwd_out, "apd.npy"))
        ecg = np.load(os.path.join(fwd_out, "ecg.npy"))
        ref_lat = np.load(os.path.join(c1, "ref_lat.npy"))
        ref_apd = np.load(os.path.join(c1, "ref_apd.npy"))
        ref_ecg = np.load(os.path.join(c1, "ref_ecg_clean.npy"))
        lat_mae = float(np.mean(np.abs(lat - ref_lat)))
        apd_mae = float(np.mean(np.abs(apd - ref_apd)))
        ecg_max = float(np.max(np.abs(ecg - ref_ecg)))
        print(f"[SMOKE FORWARD] LAT_MAE={lat_mae:.3e} ms | APD_MAE={apd_mae:.3e} ms | ECG_MAX_DIFF={ecg_max:.3e} mV")
        assert lat_mae < 1e-3, f"Forward LAT mismatch: {lat_mae}"
        assert apd_mae < 1e-3, f"Forward APD mismatch: {apd_mae}"
        assert ecg_max < 1e-4, f"Forward ECG mismatch: {ecg_max}"

        # 2. Inverse CLI sanity check on both tiny public smoke cases
        for cid in cases:
            cdir = os.path.join(smoke_root, cid)
            odir = os.path.join(tmpdir, f"inf_{cid}")
            subprocess.run(
                [sys.executable, "/workspace/cli.py", "infer", "--case-dir", cdir, "--out-dir", odir],
                check=True,
            )
            mesh = load_mesh_npz(os.path.join(cdir, "mesh.npz"))
            with open(os.path.join(cdir, "meta.json"), "r", encoding="utf-8") as f:
                meta = json.load(f)
            pred = np.load(os.path.join(odir, "node_labels.npy"))
            ecg_rec = np.load(os.path.join(odir, "ecg_reconstructed.npy"))
            with open(os.path.join(odir, "ep_params.json"), "r", encoding="utf-8") as f:
                ep = json.load(f)

            assert pred.shape == (mesh["xyz"].shape[0],), f"Bad label shape: {pred.shape}"
            assert set(np.unique(pred).tolist()).issubset({0, 1, 2}), "Labels must be in {0, 1, 2}"
            assert ecg_rec.shape == (8, meta["n_samples"]), f"Bad ECG shape: {ecg_rec.shape}"
            assert REQUIRED_EP_KEYS.issubset(ep.keys()), f"Missing EP keys: {REQUIRED_EP_KEYS - set(ep.keys())}"
            assert all(np.isfinite(float(ep[k])) for k in REQUIRED_EP_KEYS), "Non-finite EP params"

            pen = compute_anatomical_penalties(pred, mesh["xyz"], mesh["tv"], mesh["tm"])
            bz_v = check_bz_halo_consistency(pred, mesh["xyz"], mesh["tv"], bz_radius_cm=float(meta["bz_radius_cm"]))
            gt = np.load(os.path.join(cdir, "ref_scar_mask.npy"))
            dices = compute_dice_scores(pred, gt)
            print(
                f"[SMOKE INFER] {cid}: Dice_Scar={dices['scar']:.3f}, Dice_BZ={dices['bz']:.3f}, "
                f"RV_FP={pen['rv_fp_count']}, BZ_viol={bz_v:.3f}"
            )
            assert pen["rv_fp_count"] == 0, "RV false positives detected"
            assert bz_v == 0.0, f"BZ halo violation: {bz_v}"
            if cid == "case_smoke_00_healthy":
                assert pen["scar_burden"] <= 0.01, f"Healthy false alarm: {pen['scar_burden']}"
            else:
                assert dices["scar"] >= 0.65, f"Smoke anterior scar Dice too low: {dices['scar']}"

    print("SMOKE CHECK PASSED.")


if __name__ == "__main__":
    main()
