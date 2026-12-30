#!/usr/bin/env bash
# Control 6 (ultra_strong_no_sim_guidance): Has ST-preserving detrending, swap/inversion detection,
# EMG burst masking, and Einthoven WLS, BUT skips guided diffusion & class-template precordial coupling
# (uses plain masked VAE optimization on Mode-1 and standard unguided CFG diffusion on Mode-2).
set -euo pipefail
sed -n '1,/Quick public smoke test/p' /solution/solve.sh | bash >/dev/null
cat <<'PYEOF' > /workspace/run_pipeline.py
#!/usr/bin/env python3
import argparse, json, math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from generate import (
    FS_DEFAULT,
    N_SAMPLES,
    _extract_median_beat,
    detect_emg_burst_mask,
    detect_r_peaks_robust,
    detect_swap_and_inversions,
    detrend_st_preserving,
    generation_from_net,
    get_class_reference_beat,
    load_pretrained_models,
    load_reference_corpus,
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
    rc = load_reference_corpus()
    enc, dec, mini, unet, sched, z_std = models["encoder"], models["decoder"], models["mini_decoder"], models["unet"], models["scheduler"], models["z_std"]
    out = []

    for case in payload["cases"]:
        cid, mode, seed = case["case_id"], case["mode"], int(case["seed"])
        pat = case["patient"]
        ctx = infer_clinical_context(case, cohort, tb)
        emb_t = torch.from_numpy(ctx["fused_embedding"]).to(dev).view(1, 1, -1)

        if mode == "restore":
            obs = case["observation"]
            ecg_obs = np.asarray(obs["ecg_observed"], dtype=np.float64)
            vm = detect_emg_burst_mask(ecg_obs, obs.get("missing_leads", []))
            rp = detect_r_peaks_robust(ecg_obs, vm)
            hr_est = float(60.0 / np.mean(np.diff(rp) / FS_DEFAULT)) if len(rp) >= 2 else 75.0
            det = detrend_st_preserving(ecg_obs, vm, rp)
            rb = get_class_reference_beat(rc, ctx["inferred_class"], hr_est)
            sw, inv, un, mun = detect_swap_and_inversions(det, vm, rp, rb)
            wls, mwls = reconstruct_frontal_wls(un, mun)
            # Plain masked VAE optimization without guided diffusion or precordial class prior!
            y_t = torch.from_numpy(wls.T.astype(np.float32)).unsqueeze(0).to(dev)
            m_t = torch.from_numpy(mwls.T.astype(np.float32)).unsqueeze(0).to(dev)
            with torch.no_grad():
                z0 = enc(y_t, noise=torch.zeros(1, 4, 256, device=dev))[0]
            z_p = z0.clone().detach().requires_grad_(True)
            opt = torch.optim.Adam([z_p], lr=0.06)
            for _ in range(25):
                opt.zero_grad()
                x_d = dec(z_p)
                loss = (F.huber_loss(x_d, y_t, reduction="none", delta=0.10) * m_t).sum() / (m_t.sum() + 1e-6) + 0.3 * interlead_constraint_loss(x_d.permute(0, 2, 1))
                loss.backward()
                opt.step()
            with torch.no_grad():
                ecg_out = project_frontal_einthoven_goldberger(dec(z_p).squeeze(0).cpu().numpy().T)
                beat_dec = mini(z_p).squeeze(0).cpu().numpy().T
            rp2 = detect_r_peaks_robust(ecg_out, np.ones((12, N_SAMPLES)))
            beat_out = project_frontal_einthoven_goldberger(_extract_median_beat(ecg_out, np.ones((12, N_SAMPLES)), rp2) if len(rp2) >= 2 else beat_dec)
            ode = calibrate_ode_parameters(beat_out, 2.0 * math.pi * hr_est / 60.0, device=dev, n_iters=45)
        else:
            sw, inv = "none", []
            hr = float(pat["reported_hr"])
            cond = prepare_condition_dict(pat["age"], pat["gender"], hr, dev)
            z_norm = generation_from_net(sched, unet, 1, dev, emb_t, cond, guidance_scale=1.8, seed=seed)
            with torch.no_grad():
                z = z_norm * z_std
                ecg_out = project_frontal_einthoven_goldberger(dec(z).squeeze(0).cpu().numpy().T)
                beat_dec = mini(z).squeeze(0).cpu().numpy().T
            rp2 = detect_r_peaks_robust(ecg_out, np.ones((12, N_SAMPLES)))
            hr_est = float(60.0 / np.mean(np.diff(rp2) / FS_DEFAULT)) if len(rp2) >= 2 else hr
            beat_out = project_frontal_einthoven_goldberger(_extract_median_beat(ecg_out, np.ones((12, N_SAMPLES)), rp2) if len(rp2) >= 2 else beat_dec)
            ode = calibrate_ode_parameters(beat_out, 2.0 * math.pi * hr_est / 60.0, device=dev, n_iters=45)

        out.append({
            "case_id": cid,
            "mode": mode,
            "retrieved_admission_ids": ctx["retrieved_admission_ids"],
            "inferred_class": ctx["inferred_class"],
            "detected_swap": sw,
            "inverted_leads": inv,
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
