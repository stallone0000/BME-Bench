#!/usr/bin/env bash
set -euo pipefail
# Control 3: decoupled_or_static
# Fixes ONLY static upstream Kaapana bugs (seg_check, dice_evaluation, ensemble comb, fed_dc,
# variance/client-0, recovery mode, dropout quorum), while keeping naive voxel features,
# sample-weighted FedAvg, fixed 50/50 Spec(FL), and raw argmax decoding!

cp /workspace/fedrad/runtime/ct_features.py /tmp/starter_ct_features.py
cp /workspace/fedrad/runtime/seg_model.py /tmp/starter_seg_model.py
bash /solution/solve.sh

# Restore starter naive voxel features & starter basic CE trainer
cp /tmp/starter_ct_features.py /workspace/fedrad/runtime/ct_features.py
cp /tmp/starter_seg_model.py /workspace/fedrad/runtime/seg_model.py

# Replace class-aware aggregation with plain FedAvg and histogram sketch with weighted percentile avg
python3 - <<'PY'
from pathlib import Path

# 1. Simplify ensemble.py to fixed 50/50 Spec(FL) + raw argmax (keeping fixed ensemble_model_combinations!)
ep = Path("/workspace/fedrad/nnunet_pipeline/ensemble.py")
etxt = ep.read_text(encoding="utf-8")
idx = etxt.index("def decode_segmentation_mask(")
etxt = etxt[:idx] + '''def decode_segmentation_mask(probs, spacing):
    return np.argmax(probs, axis=0).astype(np.int64)


def specialize_predictions(fl_probs, local_probs, site_context=None, spacing=(1.5, 1.25, 1.25)):
    spec_probs = ensemble_probability_maps([fl_probs, local_probs], weights=[0.5, 0.5])
    return spec_probs, decode_segmentation_mask(spec_probs, spacing=spacing)
'''
ep.write_text(etxt, encoding="utf-8")

# 2. Simplify run_nnunet_federated.py to fixed parallel variance + plain fed_avg (no histogram, no class-aware agg!)
rp = Path("/workspace/fedrad/nnunet_federated/run_nnunet_federated.py")
rtxt = rp.read_text(encoding="utf-8")
rtxt = rtxt.replace(
    'if "hist_counts" in stats and stats["hist_counts"]:',
    'if False and "hist_counts" in stats:',
)
rtxt = rtxt.replace(
    "processed_site_model_weights_dict = self._class_aware_aggregate(\n                    site_model_weights_dict, federated_round\n                )",
    "processed_site_model_weights_dict = self.fed_avg(site_model_weights_dict)",
)
rtxt = rtxt.replace(
    "processed_site_model_weights_dict = self._class_aware_aggregate(\n                        site_model_weights_dict, federated_round\n                    )",
    "processed_site_model_weights_dict = self.fed_avg(site_model_weights_dict)",
)
rtxt = rtxt.replace(
    "from fedrad.runtime.ct_features import calibrate_scan_hu_anatomical",
    "calibrate_scan_hu_anatomical = lambda x: x",
)
rp.write_text(rtxt, encoding="utf-8")
print("Control decoupled_or_static applied.")
PY
