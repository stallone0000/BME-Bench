#!/usr/bin/env bash
# Control 3 (decoupled_unguided): Installs fixed upstream modules & EHR retrieval,
# but runs unguided ECGconditional diffusion without ODE/Einthoven/artifact/swap coupling.
set -euo pipefail
sed -n '1,/Quick public smoke test/p' /solution/solve.sh | bash >/dev/null
cat <<'PYEOF' > /workspace/run_pipeline.py
#!/usr/bin/env python3
import argparse, json, math
from pathlib import Path
import numpy as np
import torch
from generate import generation_from_net, load_pretrained_models, prepare_condition_dict
from utils.ecg_simulator import calibrate_ode_parameters
from utils.experience_rag import infer_clinical_context, retrieve_similar_admissions
from utils.path_utils import ensure_exists
from utils.simulator_trainer import euler_ode_loss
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
    out = []
    for case in payload["cases"]:
        ctx = infer_clinical_context(case, cohort, tb)
        pat = case["patient"]
        hr = float(pat.get("reported_hr") or 75.0)
        emb = torch.from_numpy(ctx["fused_embedding"]).to(dev).view(1, 1, -1)
        cond = prepare_condition_dict(pat["age"], pat["gender"], hr, dev)
        z_norm = generation_from_net(models["scheduler"], models["unet"], 1, dev, emb, cond, seed=int(case["seed"]))
        with torch.no_grad():
            z = z_norm * models["z_std"]
            ecg = models["decoder"](z).squeeze(0).cpu().numpy().T
            beat = models["mini_decoder"](z).squeeze(0).cpu().numpy().T
        ode = calibrate_ode_parameters(beat, 2.0 * math.pi * hr / 60.0, device=dev, n_iters=35)
        out.append({
            "case_id": case["case_id"],
            "mode": case["mode"],
            "retrieved_admission_ids": ctx["retrieved_admission_ids"],
            "inferred_class": ctx["inferred_class"],
            "detected_swap": "none",
            "inverted_leads": [],
            "ecg_12lead": np.round(ecg, 5).tolist(),
            "beat_12lead": np.round(beat, 5).tolist(),
            "calibrated_ode_params": ode,
        })
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"cases": out}, open(args.output, "w"))

if __name__ == "__main__":
    main()
PYEOF
chmod +x /workspace/run_pipeline.py
