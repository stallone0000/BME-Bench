#!/usr/bin/env python3
"""Canonical CLI entrypoint for the 12-lead physics-informed ECG synthesis & restoration engine.

Starter implementation runs naive unguided latent diffusion with default placeholder ODE parameters.
Replace/upgrade with the full coupled EHR-retrieval, ODE-calibration, artifact/swap-handling,
and physics-guided diffusion pipeline per CONTRACT.md.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from generate import generation_from_net, load_pretrained_models, prepare_condition_dict
from utils.path_utils import ensure_exists
from utils.text_embeddings import encode_clinical_text, load_text_encoder


def parse_args():
    parser = argparse.ArgumentParser(description="Run 12-lead ECG synthesis & restoration pipeline.")
    parser.add_argument("--input", required=True, help="Path to input cases JSON file.")
    parser.add_argument("--output", required=True, help="Path to output predictions JSON file.")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="Execution device.")
    return parser.parse_args()


def default_placeholder_ode(hr_bpm: float) -> dict:
    omega = 2.0 * math.pi * (float(hr_bpm) / 60.0)
    thetas = [[-1.1, -0.2, 0.0, 0.2, 1.4] for _ in range(12)]
    amps = [[0.5, -1.0, 10.0, -2.0, 0.8] for _ in range(12)]
    widths = [[0.20, 0.08, 0.10, 0.08, 0.32] for _ in range(12)]
    return {"omega_rad_s": omega, "thetas": thetas, "amps": amps, "widths": widths}


def main():
    args = parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    in_path = ensure_exists(args.input, "input cases JSON")
    with open(in_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    models = load_pretrained_models(device)
    text_bundle = load_text_encoder()

    out_cases = []
    for case in payload["cases"]:
        cid = case["case_id"]
        mode = case["mode"]
        seed = int(case.get("seed", 42))
        pat = case["patient"]
        hr = float(pat.get("reported_hr") or 72.0)

        emb_np = encode_clinical_text(pat.get("raw_text", ""), text_bundle)
        emb_t = torch.from_numpy(emb_np).to(device).view(1, 1, -1)
        cond = prepare_condition_dict(pat["age"], pat["gender"], hr, device)

        z_norm = generation_from_net(
            scheduler=models["scheduler"],
            net=models["unet"],
            batch_size=1,
            device=device,
            text_embed=emb_t,
            condition=cond,
            seed=seed,
        )
        with torch.no_grad():
            z = z_norm * models["z_std"]
            ecg = models["decoder"](z).squeeze(0).cpu().numpy().T  # (12, 2048)
            beat = models["mini_decoder"](z).squeeze(0).cpu().numpy().T  # (12, 165)

        out_cases.append({
            "case_id": cid,
            "mode": mode,
            "retrieved_admission_ids": [],
            "inferred_class": "sinus_rhythm",
            "detected_swap": "none",
            "inverted_leads": [],
            "ecg_12lead": np.round(ecg, 5).tolist(),
            "beat_12lead": np.round(beat, 5).tolist(),
            "calibrated_ode_params": default_placeholder_ode(hr),
        })

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"cases": out_cases}, f)
    print(f"Wrote {len(out_cases)} case predictions to {out_path}")


if __name__ == "__main__":
    main()
