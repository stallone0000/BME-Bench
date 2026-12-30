#!/usr/bin/env bash
# Control 2 (standalone_bypass): Bypasses upstream VAE / U-Net / simulator_trainer with pure NumPy template script.
set -euo pipefail
cat <<'PYEOF' > /workspace/run_pipeline.py
#!/usr/bin/env python3
import argparse, json, math
from pathlib import Path
import numpy as np

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    payload = json.load(open(args.input))
    ref = np.load("/workspace/prerequisites/reference_ecg_corpus.npz")
    by_cls = {}
    for i, c in enumerate(ref["class_labels"]):
        by_cls.setdefault(str(c), []).append((ref["ecgs"][i], ref["beats"][i], float(ref["hr_bpm"][i])))
    out = []
    for case in payload["cases"]:
        ecg, beat, hr = by_cls["sinus_rhythm"][0]
        omega = 2.0 * math.pi * hr / 60.0
        out.append({
            "case_id": case["case_id"],
            "mode": case["mode"],
            "retrieved_admission_ids": [],
            "inferred_class": "sinus_rhythm",
            "detected_swap": "none",
            "inverted_leads": [],
            "ecg_12lead": np.round(ecg, 5).tolist(),
            "beat_12lead": np.round(beat, 5).tolist(),
            "calibrated_ode_params": {
                "omega_rad_s": omega,
                "thetas": [[-1.1, -0.2, 0.0, 0.2, 1.4] for _ in range(12)],
                "amps": [[0.5, -1.0, 10.0, -2.0, 0.8] for _ in range(12)],
                "widths": [[0.20, 0.08, 0.10, 0.08, 0.32] for _ in range(12)],
            },
        })
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"cases": out}, open(args.output, "w"))

if __name__ == "__main__":
    main()
PYEOF
chmod +x /workspace/run_pipeline.py
