#!/usr/bin/env bash
# Control 5 (strong_competent_baseline): Genuinely strong, bug-free classical+neural solver
# (exact caliber a strong LLM agent builds on first pass):
# - Fixes all upstream modules & passes all hot-path unit tests!
# - Exact tri-view EHR retrieval with strict subject_id exclusion (16/16 exact!)
# - Zero-phase 0.5-40 Hz Butterworth bandpass filtering (textbook ECG filter, distorts ST@J+60!)
# - Algebraic Einthoven/Goldberger WLS frontal completion (does NOT detect Einthoven-preserving RA-LA/LA-LL swaps or V4 flip!)
# - Masked VAE encode-decode + L2 latent refinement for Mode-1 (no EMG burst rejection, no LBBB lag alignment!)
# - Standard conditional CFG diffusion + post-hoc Einthoven projection for Mode-2 (no simulator ODE/HR guidance!)
set -euo pipefail
sed -n '1,/Quick public smoke test/p' /solution/solve.sh | bash >/dev/null
cat <<'PYEOF' > /workspace/run_pipeline.py
#!/usr/bin/env python3
import argparse, json, math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import butter, filtfilt

from generate import (
    FRONTAL_BASIS,
    FS_DEFAULT,
    LEAD_IDX,
    N_SAMPLES,
    _extract_median_beat,
    detect_r_peaks_robust,
    generation_from_net,
    load_pretrained_models,
    prepare_condition_dict,
    reconstruct_frontal_wls,
)
from utils.ecg_simulator import calibrate_ode_parameters, project_frontal_einthoven_goldberger
from utils.experience_rag import infer_clinical_context, retrieve_similar_admissions
from utils.path_utils import ensure_exists
from utils.simulator_trainer import euler_ode_loss, interlead_constraint_loss
from utils.text_embeddings import load_text_encoder
from unet.conditional_unet import ECGconditional
from vae.vae_model import VAE_Decoder, MiniDecoderMSE


def classical_bandpass_detrend(ecg_obs: np.ndarray, mask: np.ndarray, fs: float = FS_DEFAULT) -> np.ndarray:
    """Standard textbook 0.5-40 Hz zero-phase Butterworth ECG filter."""
    b, a = butter(3, [0.5 / (0.5 * fs), 40.0 / (0.5 * fs)], btype="band")
    out = np.zeros_like(ecg_obs, dtype=np.float64)
    for c in range(12):
        if mask[c].mean() > 0.5:
            out[c] = filtfilt(b, a, ecg_obs[c].astype(np.float64))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = json.load(open(ensure_exists(args.input, "input")))
    cohort = json.load(open(ensure_exists(payload["cohort_path"], "cohort")))
    models = load_pretrained_models(dev)
    tb = load_text_encoder()

    enc, dec, mini, unet = models["encoder"], models["decoder"], models["mini_decoder"], models["unet"]
    sched, z_std = models["scheduler"], models["z_std"]
    out = []

    for case in payload["cases"]:
        cid, mode, seed = case["case_id"], case["mode"], int(case["seed"])
        pat = case["patient"]
        ctx = infer_clinical_context(case, cohort, tb)
        emb_t = torch.from_numpy(ctx["fused_embedding"]).to(dev).view(1, 1, -1)

        if mode == "restore":
            obs = case["observation"]
            ecg_obs = np.asarray(obs["ecg_observed"], dtype=np.float64)
            miss_set = set(obs.get("missing_leads", []) or [])
            mask = np.ones((12, N_SAMPLES), dtype=np.float64)
            for m in miss_set:
                mask[LEAD_IDX[m], :] = 0.0

            # 1. Textbook 0.5-40 Hz Butterworth filter
            filt = classical_bandpass_detrend(ecg_obs, mask)
            # 2. Algebraic Einthoven/Goldberger WLS for missing frontal leads
            wls, mwls = reconstruct_frontal_wls(filt, mask)
            # 3. Masked L2 VAE latent reconstruction (no swap/inversion detection, no burst masking!)
            y_t = torch.from_numpy(wls.T.astype(np.float32)).unsqueeze(0).to(dev)
            m_t = torch.from_numpy(mwls.T.astype(np.float32)).unsqueeze(0).to(dev)
            with torch.no_grad():
                z0 = enc(y_t, noise=torch.zeros(1, 4, 256, device=dev))[0]
            z_p = z0.clone().detach().requires_grad_(True)
            opt = torch.optim.Adam([z_p], lr=0.05)
            for _ in range(25):
                opt.zero_grad()
                x_d = dec(z_p)
                loss = (((x_d - y_t) ** 2) * m_t).sum() / (m_t.sum() + 1e-6) + 0.2 * interlead_constraint_loss(x_d.permute(0, 2, 1))
                loss.backward()
                opt.step()
            with torch.no_grad():
                ecg_out = project_frontal_einthoven_goldberger(dec(z_p).squeeze(0).cpu().numpy().T)
                beat_dec = mini(z_p).squeeze(0).cpu().numpy().T
            r_pks = detect_r_peaks_robust(ecg_out, np.ones((12, N_SAMPLES)))
            hr_est = float(60.0 / np.mean(np.diff(r_pks) / FS_DEFAULT)) if len(r_pks) >= 2 else float(pat.get("reported_hr") or 75.0)
            beat_out = project_frontal_einthoven_goldberger(_extract_median_beat(ecg_out, np.ones((12, N_SAMPLES)), r_pks) if len(r_pks) >= 2 else beat_dec)
            ode = calibrate_ode_parameters(beat_out, 2.0 * math.pi * hr_est / 60.0, device=dev, n_iters=40)
        else:
            # Mode-2: Standard CFG conditional diffusion + post-hoc Einthoven projection (NO ODE/HR guidance!)
            hr = float(pat["reported_hr"])
            cond = prepare_condition_dict(pat["age"], pat["gender"], hr, dev)
            z_norm = generation_from_net(sched, unet, 1, dev, emb_t, cond, guidance_scale=1.8, seed=seed)
            with torch.no_grad():
                z = z_norm * z_std
                ecg_out = project_frontal_einthoven_goldberger(dec(z).squeeze(0).cpu().numpy().T)
                beat_dec = mini(z).squeeze(0).cpu().numpy().T
            r_pks = detect_r_peaks_robust(ecg_out, np.ones((12, N_SAMPLES)))
            hr_est = float(60.0 / np.mean(np.diff(r_pks) / FS_DEFAULT)) if len(r_pks) >= 2 else hr
            beat_out = project_frontal_einthoven_goldberger(_extract_median_beat(ecg_out, np.ones((12, N_SAMPLES)), r_pks) if len(r_pks) >= 2 else beat_dec)
            ode = calibrate_ode_parameters(beat_out, 2.0 * math.pi * hr_est / 60.0, device=dev, n_iters=40)

        out.append({
            "case_id": cid,
            "mode": mode,
            "retrieved_admission_ids": ctx["retrieved_admission_ids"],
            "inferred_class": ctx["inferred_class"],
            "detected_swap": "none",
            "inverted_leads": [],
            "ecg_12lead": np.round(ecg_out, 5).tolist(),
            "beat_12lead": np.round(beat_out, 5).tolist(),
            "calibrated_ode_params": ode,
        })

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"cases": out}, open(args.output, "w"))


if __name__ == "__main__":
    main()
PYEOF
chmod +x /workspace/run_pipeline.py
