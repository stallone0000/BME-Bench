"""Federated 3D segmentation training workflow subclass (round -2 fingerprinting through final export)."""

import json
import math
import os
import shutil
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from fedrad.kaapana_federated.KaapanaFederatedTraining import (
    KaapanaFederatedTrainingBase,
    timeit,
)


def extract_site_fingerprint(
    cases: List[Dict[str, Any]],
    site_name: str = "site",
    mode: str = "estimate",
) -> Dict[str, Any]:
    """Extract per-site dataset fingerprint without leaking raw patient voxels in estimate mode."""
    shapes_after_crop = []
    spacings = []
    fg_per_case = []

    for case in cases:
        hu = np.asarray(case["hu"], dtype=np.float32)
        obs = np.asarray(case["obs"], dtype=np.int64)
        shapes_after_crop.append([int(x) for x in hu.shape])
        spacings.append([float(s) for s in case["spacing"]])
        fg = hu[obs > 0]
        if fg.size > 0:
            fg_per_case.append(fg)

    if fg_per_case:
        all_fg = np.concatenate(fg_per_case).astype(np.float64)
        p005, med, p995 = np.percentile(all_fg, [0.5, 50.0, 99.5])
        ch0 = {
            "mean": float(np.mean(all_fg)),
            "std": float(np.std(all_fg)),
            "median": float(med),
            "min": float(np.min(all_fg)),
            "max": float(np.max(all_fg)),
            "percentile_00_5": float(p005),
            "percentile_99_5": float(p995),
        }
    else:
        ch0 = {
            "mean": -300.0,
            "std": 150.0,
            "median": -300.0,
            "min": -800.0,
            "max": 100.0,
            "percentile_00_5": -700.0,
            "percentile_99_5": 80.0,
        }

    return {
        "site_name": site_name,
        "spacings": spacings,
        "shapes_after_crop": shapes_after_crop,
        "foreground_intensity_properties_per_channel": {"0": ch0},
        "median_relative_size_after_cropping": 1.0,
    }


class nnUNetFederatedTraining(KaapanaFederatedTrainingBase):
    @staticmethod
    def collect_intensity_properties(v_per_mod):
        """Legacy accurate voxel-pooling mode (not privacy-preserving)."""
        num_modalities = len(v_per_mod)
        results = OrderedDict()
        for mod_id in range(num_modalities):
            results[mod_id] = OrderedDict()
            w = []
            for iv in v_per_mod[str(mod_id)]:
                w += iv
            percentiles = np.array((0.5, 50.0, 99.5))
            percentile_00_5, median, percentile_99_5 = np.percentile(w, percentiles)
            results[mod_id]["median"] = float(median)
            results[mod_id]["mean"] = float(np.mean(w))
            results[mod_id]["sd"] = float(np.std(w))
            results[mod_id]["mn"] = float(np.min(w))
            results[mod_id]["mx"] = float(np.max(w))
            results[mod_id]["percentile_99_5"] = float(percentile_99_5)
            results[mod_id]["percentile_00_5"] = float(percentile_00_5)
        return results

    def estimate_global_intensity_properties(self, intensities_per_mod):
        """Estimate global intensity statistics from per-client intensity summaries."""
        results = {}
        for mod_id, all_intensities in intensities_per_mod.items():
            total_mean = 0.0
            total_variance = 0.0
            total_median = 0.0
            total_percentile_00_5 = 0.0
            total_percentile_99_5 = 0.0
            total_samples = 0
            glob_min = float("inf")
            glob_max = float("-inf")

            for stats in all_intensities:
                mean = stats["mean"]
                std = stats["std"]
                median = stats["median"]
                percentile_00_5 = stats["percentile_00_5"]
                percentile_99_5 = stats["percentile_99_5"]
                n = stats["n"]

                total_mean += mean * n
                total_samples += n
                total_variance += n * (std**2 + (mean - (total_mean / total_samples)) ** 2)

                glob_min = min(glob_min, stats["min"])
                glob_max = max(glob_max, stats["max"])

                total_median += median * n
                total_percentile_00_5 += percentile_00_5 * n
                total_percentile_99_5 += percentile_99_5 * n

            glob_mean = total_mean / total_samples
            glob_std = math.sqrt(total_variance / total_samples)
            glob_median = total_median / total_samples
            glob_percentile_00_5 = total_percentile_00_5 / total_samples
            glob_percentile_99_5 = total_percentile_99_5 / total_samples

            results[int(mod_id)] = {
                "mn": glob_min,
                "mx": glob_max,
                "mean": glob_mean,
                "sd": glob_std,
                "median": glob_median,
                "percentile_00_5": glob_percentile_00_5,
                "percentile_99_5": glob_percentile_99_5,
            }
        return results

    def __init__(self, workflow_dir=None, backend=None):
        super().__init__(workflow_dir=workflow_dir, backend=backend)

        if (
            "federated_round" in self.remote_conf_data["federated_form"]
            and self.remote_conf_data["federated_form"]["federated_round"] > -1
        ):
            self.remote_conf_data["federated_form"]["federated_total_rounds"] = (
                self.remote_conf_data["federated_form"]["federated_total_rounds"] - 1
            )

        if (
            self.remote_conf_data["workflow_form"]["train_max_epochs"]
            % self.remote_conf_data["federated_form"]["federated_total_rounds"]
            != 0
        ):
            raise ValueError("train_max_epochs has to be multiple of federated_total_rounds")
        else:
            self.remote_conf_data["workflow_form"]["epochs_per_round"] = int(
                self.remote_conf_data["workflow_form"]["train_max_epochs"]
                / self.remote_conf_data["federated_form"]["federated_total_rounds"]
            )

        self.remote_conf_data["workflow_form"]["prep_increment_step"] = "to_dataset_properties"
        self.remote_conf_data["federated_form"]["federated_total_rounds"] = (
            self.remote_conf_data["federated_form"]["federated_total_rounds"] + 1
        )
        self.remote_conf_data["workflow_form"]["fed_global_fingerprint"] = self.remote_conf_data["federated_form"][
            "global_fingerprint"
        ]
        self.remote_conf_data["workflow_form"]["fed_num_clients"] = len(self.remote_conf_data["instance_names"])

    @timeit
    def update_data(self, federated_round, tmp_central_site_info):
        if federated_round == -2:
            preprocessing_path = Path(os.path.join(self.fl_working_dir, str(federated_round)))
            voxels_in_foreground = {}
            clients_intensity_properties = {}
            dataset_fingerprints_files = []

            for idx, fname in enumerate(sorted(preprocessing_path.rglob("dataset_fingerprint.json"))):
                if "nnUNet_preprocessed" in str(fname):
                    dataset_fingerprints_files.append(fname)
                    if idx == 0:
                        with open(fname, "rb") as f:
                            concat_dataset_fingerprints = json.load(f)
                        if (
                            "foreground_intensity_properties_per_channel" in concat_dataset_fingerprints
                            and concat_dataset_fingerprints["foreground_intensity_properties_per_channel"]
                        ):
                            for mod_id, _ in concat_dataset_fingerprints[
                                "foreground_intensity_properties_per_channel"
                            ].items():
                                if self.remote_conf_data["workflow_form"]["fed_global_fingerprint"] == "accurate":
                                    voxels_in_foreground[mod_id] = concat_dataset_fingerprints[
                                        "foreground_intensity_properties_per_channel"
                                    ][mod_id]["v"]
                                elif self.remote_conf_data["workflow_form"]["fed_global_fingerprint"] == "estimate":
                                    clients_intensity_properties[mod_id] = [
                                        {
                                            **concat_dataset_fingerprints[
                                                "foreground_intensity_properties_per_channel"
                                            ][mod_id],
                                            "n": len(concat_dataset_fingerprints["spacings"]),
                                        }
                                    ]
                    else:
                        with open(fname, "rb") as f:
                            dataset_fingerprints = json.load(f)
                        for k in ["shapes_after_crop", "spacings"]:
                            concat_dataset_fingerprints[k] = concat_dataset_fingerprints[k] + dataset_fingerprints[k]
                        if (
                            "foreground_intensity_properties_per_channel" in concat_dataset_fingerprints
                            and concat_dataset_fingerprints["foreground_intensity_properties_per_channel"]
                        ):
                            for mod_id, _ in concat_dataset_fingerprints[
                                "foreground_intensity_properties_per_channel"
                            ].items():
                                if self.remote_conf_data["workflow_form"]["fed_global_fingerprint"] == "accurate":
                                    voxels_in_foreground[mod_id] = (
                                        voxels_in_foreground[mod_id]
                                        + dataset_fingerprints["foreground_intensity_properties_per_channel"][mod_id][
                                            "v"
                                        ]
                                    )
                                if self.remote_conf_data["workflow_form"]["fed_global_fingerprint"] == "estimate":
                                    clients_intensity_properties[mod_id].append(
                                        {
                                            **concat_dataset_fingerprints[
                                                "foreground_intensity_properties_per_channel"
                                            ][mod_id],
                                            "n": len(dataset_fingerprints["spacings"]),
                                        }
                                    )

            datasets = []
            for fname in sorted(preprocessing_path.rglob("dataset.json")):
                with open(fname, "rb") as f:
                    datasets.append(json.load(f))
            if len(datasets) > 0:
                for i, dataset in enumerate(datasets):
                    if i == 0:
                        ref_channels = dataset["channel_names"]
                        ref_labels = dataset["labels"]
                    else:
                        assert ref_channels == dataset["channel_names"]
                        assert ref_labels == dataset["labels"]

            if (
                "foreground_intensity_properties_per_channel" in concat_dataset_fingerprints
                and concat_dataset_fingerprints["foreground_intensity_properties_per_channel"]
            ):
                if self.remote_conf_data["workflow_form"]["fed_global_fingerprint"] == "accurate":
                    global_intensityproperties = nnUNetFederatedTraining.collect_intensity_properties(
                        voxels_in_foreground
                    )
                elif self.remote_conf_data["workflow_form"]["fed_global_fingerprint"] == "estimate":
                    global_intensityproperties = self.estimate_global_intensity_properties(clients_intensity_properties)

                for mod_id, _ in concat_dataset_fingerprints["foreground_intensity_properties_per_channel"].items():
                    concat_dataset_fingerprints["foreground_intensity_properties_per_channel"][str(mod_id)].update(
                        global_intensityproperties[int(mod_id)]
                    )

            for fname in dataset_fingerprints_files:
                with open(fname, "w", encoding="utf-8") as f:
                    json.dump(concat_dataset_fingerprints, f, indent=2, sort_keys=True)

            # Save a copy of the aggregated global fingerprint in workflow_dir for inspection
            with open(os.path.join(self.fl_working_dir, "global_dataset_fingerprint.json"), "w", encoding="utf-8") as f:
                json.dump(concat_dataset_fingerprints, f, indent=2, sort_keys=True)

            for instance_name, tmp_site_info in tmp_central_site_info.items():
                if not tmp_site_info["file_paths"]:
                    continue
                nnunet_training_file_path = tmp_site_info["file_paths"][0].replace(
                    "nnunet-preprocess", "nnunet-training"
                )
                nnunet_training_dir = nnunet_training_file_path.replace(".tar", "")
                Path(nnunet_training_dir).mkdir(exist_ok=True)
                tmp_site_info["file_paths"].append(nnunet_training_file_path)
                nnunet_training_next_object_name = tmp_site_info["next_object_names"][0].replace(
                    "nnunet-preprocess", "nnunet-training"
                )
                tmp_site_info["next_object_names"].append(nnunet_training_next_object_name)
        else:
            current_federated_round_dir = Path(os.path.join(self.fl_working_dir, str(federated_round)))
            site_model_weights_dict = self.load_model_weights(current_federated_round_dir)
            if self.aggregation_strategy == "fedavg":
                processed_site_model_weights_dict = self.fed_avg(site_model_weights_dict)
            elif self.aggregation_strategy == "feddc":
                if federated_round == -1:
                    processed_site_model_weights_dict = self.fed_avg(site_model_weights_dict)
                else:
                    processed_site_model_weights_dict = self.fed_dc(site_model_weights_dict, federated_round)
            else:
                raise ValueError("Aggregation strategy must be 'fedavg' or 'feddc'.")

            fname = self.save_model_weights(current_federated_round_dir, processed_site_model_weights_dict)

            if self.remote_conf_data["federated_form"]["federated_total_rounds"] == federated_round + 1:
                first_site = next(iter(processed_site_model_weights_dict.keys()))
                src = current_federated_round_dir / first_site / "nnunet-training"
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
            self.remote_conf_data["federated_form"]["skip_operators"] = self.remote_conf_data["federated_form"][
                "skip_operators"
            ] + ["get-input-data", "seg-check"]
            self.remote_conf_data["workflow_form"]["prep_increment_step"] = "from_dataset_properties"
        elif federated_round == -1:
            if "nnunet-preprocess" in self.remote_conf_data["federated_form"]["federated_operators"]:
                self.remote_conf_data["federated_form"]["federated_operators"].remove("nnunet-preprocess")
            self.remote_conf_data["workflow_form"]["prep_increment_step"] = ""
        else:
            self.remote_conf_data["workflow_form"]["train_continue"] = True
            self.run_in_parallel = False
