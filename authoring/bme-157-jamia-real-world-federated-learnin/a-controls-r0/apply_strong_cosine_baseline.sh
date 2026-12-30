#!/usr/bin/env bash
set -euo pipefail
# Control 5: strong_cosine_baseline
# Even stronger classical FL baseline: fixes ALL upstream bugs + physical-mm 21-ch features +
# canonical gauge Dice+CE + cosine-similarity site-level robust FedAvg + staleness decay +
# scalar site-level specialization + voxel-count 3D CC pruning!
# Still lacks: histogram quantile sketch, per-scan anatomical HU calibration, per-class quality/partial-label
# decoupled FL, per-class specialization, and physical-mm^3 CC post-processing!

bash /acontrols/apply_strong_competent_baseline.sh

python3 - <<'PY'
from pathlib import Path

rf = Path("/workspace/fedrad/nnunet_federated/run_nnunet_federated.py")
rft = rf.read_text(encoding="utf-8")
old_agg = '    def _class_aware_aggregate(self, site_model_weights_dict, federated_round):'
idx_start = rft.index(old_agg)
idx_end = rft.index('    @timeit\n    def update_data(')
cosine_agg = '''    def _class_aware_aggregate(self, site_model_weights_dict, federated_round):
        """Classical strong robust FL: global site-level cosine similarity weighting vs median update + staleness decay."""
        active_sites = list(site_model_weights_dict.keys())
        ref_w = site_model_weights_dict[active_sites[0]]
        prev = self._last_global_weights or ref_w
        # Flatten per-site update vectors
        deltas = {}
        for s in active_sites:
            parts = [(site_model_weights_dict[s][k].detach().cpu().float() - prev[k].detach().cpu().float()).reshape(-1) for k in ref_w]
            deltas[s] = torch.cat(parts)
        med_delta = torch.median(torch.stack([deltas[s] for s in active_sites], dim=0), dim=0).values
        med_norm = float(med_delta.norm().item()) + 1e-8

        site_w = {}
        for s in active_sites:
            d = deltas[s]
            cos = float(torch.dot(d, med_delta).item()) / (float(d.norm().item()) * med_norm + 1e-8)
            lag = int(self._last_round_metadata.get(s, {}).get("staleness", 0))
            site_w[s] = max(0.05, max(0.0, cos) ** 2) / (1.0 + 0.85 * float(lag))
        tot_w = sum(site_w.values())

        agg = collections.OrderedDict()
        for k in ref_w.keys():
            acc = sum(site_model_weights_dict[s][k].detach().cpu().float() * (site_w[s] / tot_w) for s in active_sites)
            agg[k] = acc.to(ref_w[k].dtype)
        self._last_global_weights = {k: v.clone() for k, v in agg.items()}
        out = collections.OrderedDict()
        for s in active_sites:
            out[s] = {k: v.clone() for k, v in agg.items()}
        return out

'''
rft = rft[:idx_start] + cosine_agg + rft[idx_end:]
rf.write_text(rft, encoding="utf-8")
print("Control strong_cosine_baseline applied.")
PY
