"""Fixed privacy-preserving Round -2 exact histogram fingerprinting & recovery-safe nnUNetFederatedTraining."""

import json
import math
import os
import shutil
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from fedrad.kaapana_federated.KaapanaFederatedTraining import KaapanaFederatedTrainingBase, timeit

HIST_BINS = 256
HIST_MIN = -1200.0
HIST_MAX = 800.0


def extract_site_fingerprint(cases: List[Dict[str, Any]], site_name: str = "site", mode: str = "estimate") -> Dict[str, Any]:
    shapes_after_crop = []
    spacings = []
    fg_list = []
    for case in cases:
        hu = np.asarray(case["hu"], dtype=np.float64)
        obs = np.asarray(case["obs"], dtype=np.int64)
        shapes_after_crop.append([int(x) for x in hu.shape])
        spacings.append([float(s) for s in case["spacing"]])
        fg = hu[obs > 0]
        if fg.size > 0:
            fg_list.append(fg)

    if fg_list:
        all_fg = np.concatenate(fg_list)
        p005, med, p995 = np.percentile(all_fg, [0.5, 50.0, 99.5])
        counts, _ = np.histogram(np.clip(all_fg, HIST_MIN, HIST_MAX), bins=HIST_BINS, range=(HIST_MIN, HIST_MAX))
        ch0 = {
            "count": int(all_fg.size),
            "sum": float(np.sum(all_fg)),
            "sum_sq": float(np.sum(all_fg * all_fg)),
            "mean": float(np.mean(all_fg)),
            "std": float(np.std(all_fg)),
            "min": float(np.min(all_fg)),
            "max": float(np.max(all_fg)),
            "percentile_00_5": float(p005),
            "median": float(med),
            "percentile_99_5": float(p995),
            "hist_counts": [int(c) for c in counts],
            "hist_range": [HIST_MIN, HIST_MAX],
        }
    else:
        ch0 = {
            "count": 0, "sum": 0.0, "sum_sq": 0.0, "mean": -300.0, "std": 150.0,
            "min": -800.0, "max": 100.0, "percentile_00_5": -700.0, "median": -300.0, "percentile_99_5": 80.0,
            "hist_counts": [0] * HIST_BINS, "hist_range": [HIST_MIN, HIST_MAX],
        }
    return {
        "site_name": site_name,
        "spacings": spacings,
        "shapes_after_crop": shapes_after_crop,
        "foreground_intensity_properties_per_channel": {"0": ch0},
        "median_relative_size_after_cropping": 1.0,
    }


def _quantile_from_hist(counts: np.ndarray, lo: float, hi: float, q: float) -> float:
    total = float(counts.sum())
    if total <= 0:
        return 0.5 * (lo + hi)
    cdf = np.cumsum(counts, dtype=np.float64)
    target = q * total
    idx = int(np.searchsorted(cdf, target, side="left"))
    idx = min(max(idx, 0), len(counts) - 1)
    bw = (hi - lo) / float(len(counts))
    prev = float(cdf[idx - 1]) if idx > 0 else 0.0
    frac = (target - prev) / max(float(counts[idx]), 1.0)
    return float(lo + (idx + np.clip(frac, 0.0, 1.0)) * bw)


class nnUNetFederatedTraining(KaapanaFederatedTrainingBase):
    def estimate_global_intensity_properties(self, intensities_per_mod):
        results = {}
        for mod_id, all_stats in intensities_per_mod.items():
            tot_n = sum(int(s.get("count", 0)) for s in all_stats)
            tot_sum = sum(float(s.get("sum", 0.0)) for s in all_stats)
            tot_sq = sum(float(s.get("sum_sq", 0.0)) for s in all_stats)
            g_min = min(float(s["min"]) for s in all_stats if int(s.get("count", 0)) > 0)
            g_max = max(float(s["max"]) for s in all_stats if int(s.get("count", 0)) > 0)
            g_mean = tot_sum / max(tot_n, 1)
            g_var = max(0.0, (tot_sq / max(tot_n, 1)) - g_mean * g_mean)
            g_sd = math.sqrt(g_var)
            hist_sum = np.sum([np.asarray(s["hist_counts"], dtype=np.float64) for s in all_stats], axis=0)
            lo, hi = all_stats[0]["hist_range"]
            p005 = max(g_min, _quantile_from_hist(hist_sum, lo, hi, 0.005))
            med = _quantile_from_hist(hist_sum, lo, hi, 0.50)
            p995 = min(g_max, _quantile_from_hist(hist_sum, lo, hi, 0.995))
            results[int(mod_id)] = {
                "mn": g_min, "mx": g_max, "mean": g_mean, "sd": g_sd,
                "median": med, "percentile_00_5": p005, "percentile_99_5": p995,
            }
        return results

    def __init__(self, workflow_dir=None, backend=None):
        super().__init__(workflow_dir=workflow_dir, backend=backend)
        is_recovery = "federated_round" in self.remote_conf_data["federated_form"]
        if not is_recovery:
            total_train = int(self.remote_conf_data["federated_form"]["federated_total_rounds"])
            if self.remote_conf_data["workflow_form"]["train_max_epochs"] % total_train != 0:
                raise ValueError("train_max_epochs has to be multiple of federated_total_rounds")
            self.remote_conf_data["workflow_form"]["epochs_per_round"] = int(
                self.remote_conf_data["workflow_form"]["train_max_epochs"] // total_train
            )
            self.remote_conf_data["workflow_form"]["prep_increment_step"] = "to_dataset_properties"
            self.remote_conf_data["federated_form"]["federated_total_rounds"] = total_train + 1
            self.remote_conf_data["workflow_form"]["fed_global_fingerprint"] = self.remote_conf_data["federated_form"]["global_fingerprint"]
            self.remote_conf_data["workflow_form"]["fed_num_clients"] = len(self.remote_conf_data["instance_names"])

    @timeit
    def update_data(self, federated_round, tmp_central_site_info):
        if federated_round == -2:
            preprocessing_path = Path(os.path.join(self.fl_working_dir, str(federated_round)))
            clients_intensity_properties = {}
            dataset_fingerprints_files = []
            all_spacings = []
            all_shapes = []
            concat_dataset_fingerprints = None

            for fname in sorted(preprocessing_path.rglob("dataset_fingerprint.json")):
                if "nnUNet_preprocessed" not in str(fname):
                    continue
                dataset_fingerprints_files.append(fname)
                with open(fname, "rb") as f:
                    fp = json.load(f)
                if concat_dataset_fingerprints is None:
                    concat_dataset_fingerprints = json.loads(json.dumps(fp))
                all_spacings.extend(fp.get("spacings", []))
                all_shapes.extend(fp.get("shapes_after_crop", []))
                for mod_id, props in fp.get("foreground_intensity_properties_per_channel", {}).items():
                    clients_intensity_properties.setdefault(mod_id, []).append(props)

            concat_dataset_fingerprints["spacings"] = all_spacings
            concat_dataset_fingerprints["shapes_after_crop"] = all_shapes
            sp_arr = np.asarray(all_spacings, dtype=np.float64)
            concat_dataset_fingerprints["target_spacing"] = [float(np.median(sp_arr[:, ax])) for ax in range(3)]

            global_props = self.estimate_global_intensity_properties(clients_intensity_properties)
            for mod_id in list(concat_dataset_fingerprints["foreground_intensity_properties_per_channel"].keys()):
                concat_dataset_fingerprints["foreground_intensity_properties_per_channel"][str(mod_id)] = global_props[int(mod_id)]

            for fname in dataset_fingerprints_files:
                with open(fname, "w", encoding="utf-8") as f:
                    json.dump(concat_dataset_fingerprints, f, indent=2, sort_keys=True)
            with open(os.path.join(self.fl_working_dir, "global_dataset_fingerprint.json"), "w", encoding="utf-8") as f:
                json.dump(concat_dataset_fingerprints, f, indent=2, sort_keys=True)

            for instance_name, tmp_site_info in tmp_central_site_info.items():
                if not tmp_site_info["file_paths"]:
                    continue
                nnunet_training_file_path = tmp_site_info["file_paths"][0].replace("nnunet-preprocess", "nnunet-training")
                Path(nnunet_training_file_path.replace(".tar", "")).mkdir(exist_ok=True)
                tmp_site_info["file_paths"].append(nnunet_training_file_path)
                tmp_site_info["next_object_names"].append(tmp_site_info["next_object_names"][0].replace("nnunet-preprocess", "nnunet-training"))
        else:
            current_round_dir = Path(os.path.join(self.fl_working_dir, str(federated_round)))
            site_weights = self.load_model_weights(current_round_dir)
            if self.aggregation_strategy == "fedavg" or federated_round == -1:
                processed = self.fed_avg(site_weights)
            elif self.aggregation_strategy == "feddc":
                processed = self.fed_dc(site_weights, federated_round)
            else:
                raise ValueError("Unsupported aggregation_strategy")
            fname = self.save_model_weights(current_round_dir, processed)
            if self.remote_conf_data["federated_form"]["federated_total_rounds"] == federated_round + 1:
                first_site = next(iter(processed.keys()))
                src = current_round_dir / first_site / "nnunet-training"
                dst = os.path.join(self.workflow_dir, "nnunet-training")
                if os.path.exists(dst):
                    shutil.rmtree(dst)
                shutil.copytree(src=src, dst=dst)
                ds_src = os.path.join(os.path.dirname(fname), "dataset.json")
                if os.path.exists(ds_src):
                    shutil.copyfile(src=ds_src, dst=os.path.join(dst, "dataset.json"))

    @timeit
    def on_wait_for_jobs_end(self, federated_round):
        if federated_round == -2:
            if "nnunet-training" in self.remote_conf_data["federated_form"]["skip_operators"]:
                self.remote_conf_data["federated_form"]["skip_operators"].remove("nnunet-training")
            self.remote_conf_data["federated_form"]["skip_operators"] = self.remote_conf_data["federated_form"]["skip_operators"] + ["get-input-data", "seg-check"]
            self.remote_conf_data["workflow_form"]["prep_increment_step"] = "from_dataset_properties"
        elif federated_round == -1:
            if "nnunet-preprocess" in self.remote_conf_data["federated_form"]["federated_operators"]:
                self.remote_conf_data["federated_form"]["federated_operators"].remove("nnunet-preprocess")
            self.remote_conf_data["workflow_form"]["prep_increment_step"] = ""
        else:
            self.remote_conf_data["workflow_form"]["train_continue"] = True
            self.run_in_parallel = False
