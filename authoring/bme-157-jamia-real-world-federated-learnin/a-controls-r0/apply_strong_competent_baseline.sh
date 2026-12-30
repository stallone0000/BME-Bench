#!/usr/bin/env bash
set -euo pipefail
# Control 4: strong_competent_baseline (genuinely ruthless, bug-free, full-spec classical FL & 3D CT solver!)
# - Fixes ALL upstream Kaapana bugs (seg_check, dice_evaluation, ensemble comb, fed_dc derangement,
#   Chan's parallel variance + client-0 fix, recovery mode, dropout quorum)
# - Uses physical-mm resampling + full 21-channel multi-scale 3D physical features (global-fingerprint HU norm,
#   NO per-scan anatomical HU calibration / beam-hardening ramp removal!)
# - Uses voxel-weighted average of client percentiles (NO histogram quantile sketch!)
# - Uses class-weighted Dice + CE local training (NO partial-label absent/corrupted-class masking!)
# - Uses coordinate-wise Trimmed Mean robust FL + staleness decay (NO per-class quality-decoupled aggregation!)
# - Uses global scalar site-reliability Spec(FL) (NO per-class support/quality specialization!)
# - Uses classical voxel-count 3D CC pruning (>= 18 voxels, NOT physical mm^3 volume!)

bash /solution/solve.sh

python3 - <<'PY'
from pathlib import Path

# 1. ct_features.py: keep physical-mm resampling & 21 physical features, remove per-scan anatomical HU calibration
cf = Path("/workspace/fedrad/runtime/ct_features.py")
cft = cf.read_text(encoding="utf-8")
cft = cft.replace(
    "hu_cal = calibrate_scan_hu_anatomical(hu)",
    "hu_cal = np.asarray(hu, dtype=np.float32)",
)
cf.write_text(cft, encoding="utf-8")

# 2. run_nnunet_federated.py: keep Chan's exact variance + client-0 + recovery + dropout,
#    use voxel-weighted percentile averaging (standard estimate mode) + coordinate-wise Trimmed Mean FL!
rf = Path("/workspace/fedrad/nnunet_federated/run_nnunet_federated.py")
rft = rf.read_text(encoding="utf-8")
rft = rft.replace(
    'if "hist_counts" in stats and stats["hist_counts"]:',
    'if False and "hist_counts" in stats:',
)
old_agg = """    def _class_aware_aggregate(self, site_model_weights_dict, federated_round):"""
idx_start = rft.index(old_agg)
idx_end = rft.index("    @timeit\n    def update_data(")
strong_agg = '''    def _class_aware_aggregate(self, site_model_weights_dict, federated_round):
        """Classical strong robust FL: coordinate-wise Trimmed Mean (trims top/bottom outlier) + staleness decay."""
        active_sites = list(site_model_weights_dict.keys())
        ref_w = site_model_weights_dict[active_sites[0]]
        agg = collections.OrderedDict()
        for k in ref_w.keys():
            stacked = torch.stack([site_model_weights_dict[s][k].detach().cpu().float() for s in active_sites], dim=0)
            if len(active_sites) >= 4:
                sorted_t, _ = torch.sort(stacked, dim=0)
                trimmed = sorted_t[1:-1].mean(dim=0)
            else:
                trimmed = stacked.mean(dim=0)
            agg[k] = trimmed.to(ref_w[k].dtype)
        self._last_global_weights = {k: v.clone() for k, v in agg.items()}
        out = collections.OrderedDict()
        for s in active_sites:
            out[s] = {k: v.clone() for k, v in agg.items()}
        return out

'''
rft = rft[:idx_start] + strong_agg + rft[idx_end:]
rf.write_text(rft, encoding="utf-8")

# 3. seg_model.py: standard class-weighted Dice+CE (no absent/corrupted-class masking or shared-freezing!)
sf = Path("/workspace/fedrad/runtime/seg_model.py")
sft = sf.read_text(encoding="utf-8")
old_loss_idx = sft.index("def _class_balanced_partial_loss(")
end_loss_idx = sft.index("def _train_on_prepared(")
strong_loss = '''def _class_balanced_partial_loss(logits, target, active_classes, corrupted_classes):
    cw = torch.tensor([0.30, 1.5, 1.5, 3.2], dtype=torch.float32)
    ce = F.cross_entropy(logits, target, weight=cw)
    probs = F.softmax(logits, dim=1)
    dice_losses = []
    for c in (1, 2, 3):
        t_c = (target == c).float()
        if float(t_c.sum()) < 1.0:
            continue
        p_c = probs[:, c]
        inter = (p_c * t_c).sum()
        dice_losses.append(1.0 - (2.0 * inter + 1.0) / (p_c.sum() + t_c.sum() + 1.0))
    return (0.45 * ce + 0.55 * torch.stack(dice_losses).mean()) if dice_losses else ce


'''
sft = sft[:old_loss_idx] + strong_loss + sft[end_loss_idx:]
sft = sft.replace("freeze_shared = (global_ref is not None) and bool(corrupted & {1, 2})", "freeze_shared = False")
sf.write_text(sft, encoding="utf-8")

# 4. ensemble.py: scalar site-level specialization (50/50 or site-level N scaling, NOT per-class!)
#    + classical voxel-count 3D CC pruning (>= 18 voxels)!
ef = Path("/workspace/fedrad/nnunet_pipeline/ensemble.py")
eft = ef.read_text(encoding="utf-8")
idx_dec = eft.index("def decode_segmentation_mask(")
strong_ens = '''def decode_segmentation_mask(probs, spacing):
    pred = np.argmax(probs, axis=0).astype(np.int64)
    cleaned = np.zeros_like(pred)
    for c in (1, 2, 3):
        m = (pred == c)
        if not m.any():
            continue
        lbl, n_cc = ndimage.label(m)
        for idx in range(1, n_cc + 1):
            comp = (lbl == idx)
            if int(comp.sum()) >= 18:
                cleaned[comp] = c
    return cleaned


def specialize_predictions(fl_probs, local_probs, site_context=None, spacing=(1.5, 1.25, 1.25)):
    # Scalar site-level specialization weight (classical non-per-class blending)
    n_tr = len(site_context.get("train_cases", [])) if site_context else 5
    beta = float(np.clip(n_tr / 12.0, 0.25, 0.55))
    spec_probs = ensemble_probability_maps([fl_probs, local_probs], weights=[1.0 - beta, beta])
    return spec_probs, decode_segmentation_mask(spec_probs, spacing=spacing)
'''
eft = eft[:idx_dec] + strong_ens
ef.write_text(eft, encoding="utf-8")
print("Control strong_competent_baseline applied.")
PY
