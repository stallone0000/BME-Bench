#!/usr/bin/env python3
"""Command-line interface for cardiac digital twin forward simulation and inverse MI inference."""

import argparse
import json
import os
import time
import numpy as np

from cardiac_dt.inference.anatomical_metrics import (
    check_bz_halo_consistency,
    compute_anatomical_penalties,
)
from cardiac_dt.inference.inverse_engine import infer_patient_mi
from cardiac_dt.simulation.simulator_functions import forward_simulate
from cardiac_dt.simulation.utils import load_mesh_npz


def cmd_forward(args):
    mesh_dict = load_mesh_npz(os.path.join(args.case_dir, "mesh.npz"))
    with open(os.path.join(args.case_dir, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    scar_mask = np.load(args.scar_mask).astype(np.int32)
    params = {}
    if args.params_json:
        with open(args.params_json, "r", encoding="utf-8") as f:
            params = json.load(f)

    t0 = time.perf_counter()
    lat, apd, vm, ecg = forward_simulate(
        mesh_dict=mesh_dict,
        scar_mask=scar_mask,
        params_dict=params,
        mv_gain_scale=float(meta.get("mv_gain_scale", 1.0)),
        cycle_length=int(meta.get("n_samples", 480)),
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    os.makedirs(args.out_dir, exist_ok=True)
    np.save(os.path.join(args.out_dir, "lat.npy"), np.asarray(lat, dtype=np.float64))
    np.save(os.path.join(args.out_dir, "apd.npy"), np.asarray(apd, dtype=np.float64))
    np.save(os.path.join(args.out_dir, "ecg.npy"), np.asarray(ecg, dtype=np.float64))
    with open(os.path.join(args.out_dir, "forward_stats.json"), "w", encoding="utf-8") as f:
        json.dump({"elapsed_ms": elapsed_ms, "n_nodes": int(lat.shape[0])}, f, indent=2)


def run_single_infer(case_dir, out_dir):
    mesh_dict = load_mesh_npz(os.path.join(case_dir, "mesh.npz"))
    ecg_obs = np.load(os.path.join(case_dir, "ecg_observed.npy")).astype(np.float64)
    with open(os.path.join(case_dir, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)

    t0 = time.perf_counter()
    res = infer_patient_mi(mesh_dict=mesh_dict, ecg_observed=ecg_obs, meta_dict=meta)
    elapsed_sec = time.perf_counter() - t0

    node_labels = np.asarray(res["node_labels"], dtype=np.int32).reshape(-1)
    ecg_recon = np.asarray(res["ecg_reconstructed"], dtype=np.float64)
    ep_params = {k: float(v) for k, v in res["ep_params"].items()}
    lead_weights = np.asarray(res.get("suspect_lead_weights", np.ones(8)), dtype=np.float64).reshape(-1)

    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "node_labels.npy"), node_labels)
    np.save(os.path.join(out_dir, "ecg_reconstructed.npy"), ecg_recon)
    with open(os.path.join(out_dir, "ep_params.json"), "w", encoding="utf-8") as f:
        json.dump(ep_params, f, indent=2, sort_keys=True)

    pen = compute_anatomical_penalties(node_labels, mesh_dict["xyz"], mesh_dict["tv"], mesh_dict["tm"])
    bz_viol = check_bz_halo_consistency(
        node_labels, mesh_dict["xyz"], mesh_dict["tv"], bz_radius_cm=float(meta.get("bz_radius_cm", 0.85))
    )
    summary = {
        "case_id": meta.get("case_id", os.path.basename(os.path.normpath(case_dir))),
        "elapsed_sec": float(elapsed_sec),
        "scar_burden": float(pen["scar_burden"]),
        "bz_burden": float(pen["bz_burden"]),
        "rv_fp_count": int(pen["rv_fp_count"]),
        "bz_halo_violation": float(bz_viol),
        "suspect_lead_weights": [float(x) for x in lead_weights.tolist()],
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    return summary


def cmd_infer(args):
    run_single_infer(args.case_dir, args.out_dir)


def cmd_infer_batch(args):
    with open(args.manifest, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    os.makedirs(args.out_root, exist_ok=True)
    summaries = []
    for entry in manifest["cases"]:
        cid = entry["case_id"]
        cdir = entry["case_dir"]
        odir = os.path.join(args.out_root, cid)
        summaries.append(run_single_infer(cdir, odir))
    with open(os.path.join(args.out_root, "batch_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"cases": summaries}, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Cardiac Digital Twin Forward & Inverse MI CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_fwd = sub.add_parser("forward", help="Run forward cardiac digital twin electrophysiology simulation")
    p_fwd.add_argument("--case-dir", required=True)
    p_fwd.add_argument("--scar-mask", required=True)
    p_fwd.add_argument("--params-json", default=None)
    p_fwd.add_argument("--out-dir", required=True)
    p_fwd.set_defaults(func=cmd_forward)

    p_inf = sub.add_parser("infer", help="Run inverse MI inference for a single patient case")
    p_inf.add_argument("--case-dir", required=True)
    p_inf.add_argument("--out-dir", required=True)
    p_inf.set_defaults(func=cmd_infer)

    p_bat = sub.add_parser("infer-batch", help="Run inverse MI inference over a manifest of patient cases")
    p_bat.add_argument("--manifest", required=True)
    p_bat.add_argument("--out-root", required=True)
    p_bat.set_defaults(func=cmd_infer_batch)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
