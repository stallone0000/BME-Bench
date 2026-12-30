set -eu
# trajectory step 13
python3 - <<'PY'
from pathlib import Path
p=Path('fedrad/nnunet_pipeline/seg_check.py')
s=p.read_text().replace('from glob import glob','from tempfile import TemporaryDirectory').replace('from os.path import basename, dirname, exists, join\n','')
a=s.index('    seg_nifti_id')
b=s.index('    with open(meta_info_json_path',a)
s=s[:a]+'''    nifti_path = Path(input_nifti)
    stem = nifti_path.name.removesuffix(".nii.gz")
    candidates = [nifti_path.with_name(stem + ".json"), nifti_path.with_name(stem + "-meta.json")]
    if "--" in stem:
        candidates.append(nifti_path.with_name(stem.split("--")[-1] + "-meta.json"))
    meta_info_json_path = next((path for path in candidates if path.is_file()), None)
    if meta_info_json_path is None:
        return None

'''+s[b:]
s=s.replace('    return existing_configuration or None','''    if len(set(existing_configuration.values())) != len(existing_configuration):
        raise ValueError("ambiguous_label_ids")
    return existing_configuration or None''')
a=s.index('    gt_bin')
b=s.index('\n\ndef validate',a)
s=s[:a]+'''    overlap_count = np.count_nonzero((gt_map != 0) & (new_map != 0))
    overlap_pct = 100.0 * overlap_count / max(gt_map.size, 1)
    return overlap_pct > max_overlap_percentage, overlap_pct
'''+s[b:]
a=s.index('    for case_dir')
b=s.index('    with open(clean_path / "global_seg_info.json"',a)
s=s[:a]+'''    case_dirs = sorted(p for p in raw_path.glob("*") if p.is_dir())
    for case_dir in case_dirs:
        cid = case_dir.name
        destinations = (img_out / f"{cid}_0000.nii.gz", lbl_out / f"{cid}.nii.gz", lbl_out / f"{cid}.json")
        try:
            ct_files = sorted((case_dir / "ct").glob("*.nii.gz"))
            seg_files = sorted((case_dir / "seg").glob("*.nii.gz"))
            if len(ct_files) != 1 or not seg_files:
                raise ValueError("missing_ct_or_seg")

            base_img = nib.load(ct_files[0])
            if len(base_img.shape) != 3 or not all(base_img.shape):
                raise ValueError("invalid_ct_shape")
            if not np.isfinite(base_img.get_fdata(dtype=np.float32, caching="unchanged")).all():
                raise ValueError("nonfinite_ct")
            spacing = base_img.header.get_zooms()[:3]
            if not np.isfinite(spacing).all() or min(spacing) <= 0 or not np.isfinite(base_img.affine).all():
                raise ValueError("invalid_ct_geometry")
            merged = np.zeros(base_img.shape, dtype=np.int32)

            for seg_file in seg_files:
                cfg = get_seg_info(str(seg_file))
                if cfg is None:
                    raise ValueError("missing_seg_metadata")
                seg = nib.load(seg_file)
                if seg.shape != base_img.shape:
                    raise ValueError("seg_shape_mismatch")
                if not np.allclose(seg.affine, base_img.affine, rtol=1e-5, atol=1e-4):
                    raise ValueError("seg_affine_mismatch")
                raw = seg.get_fdata(dtype=np.float64, caching="unchanged")
                if not np.isfinite(raw).all() or not np.array_equal(raw, np.rint(raw)):
                    raise ValueError("invalid_seg_values")
                remapped = np.zeros_like(merged) if delete_non_target_labels else raw.astype(np.int32)
                for label, code in cfg.items():
                    if label in global_labels_info:
                        remapped[raw == int(code)] = global_labels_info[label]
                exceeded, percentage = check_overlap(merged, remapped, max_overlap_percentage)
                if exceeded:
                    raise ValueError(f"overlap_exceeded ({percentage:.6g}%)")
                take = (merged == 0) & (remapped != 0)
                merged[take] = remapped[take]

            if not np.any(merged):
                raise ValueError("empty_segmentation")
            with TemporaryDirectory(dir=clean_path) as temp:
                staged = [Path(temp) / dest.name for dest in destinations]
                shutil.copyfile(ct_files[0], staged[0])
                out_nii = nib.Nifti1Image(merged, base_img.affine, base_img.header)
                out_nii.set_data_dtype(np.int16 if merged.min() >= -32768 and merged.max() <= 32767 else np.int32)
                nib.save(out_nii, staged[1])
                staged[2].write_text(json.dumps(create_metadata_json(global_labels_info), indent=2), encoding="utf-8")
                for source, dest in zip(staged, destinations):
                    os.replace(source, dest)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, EOFError,
                OverflowError, nib.filebasedimages.ImageFileError) as exc:
            quarantined_cases[cid] = f"{type(exc).__name__}: {exc}"
            for dest in destinations:
                dest.unlink(missing_ok=True)
        else:
            accepted_cases.append(cid)

'''+s[b:]
p.write_text(s)

p=Path('fedrad/nnunet_pipeline/dice_evaluation.py')
s=p.read_text().replace('import torch\n','import torch\nfrom scipy.stats import rankdata\n')
s=s.replace('y_pred=y_pred, y=y, include_background=include_background\n','y_pred=y_pred, y=y, include_background=include_background, spacing=voxel_spacings\n')
s=s.replace('        # Starter preserves upstream defect: omits physical voxel spacing!\n','')
s=s.replace('range(y.shape[1] - 1)','range(y.shape[1] - int(not include_background))')
a=s.index('    max_lbl =')
b=s.index('\n\ndef evaluate_cohort',a)
s=s[:a]+'''    if pred_mask.shape != gt_mask.shape or gt_mask.ndim != 3:
        raise ValueError("Prediction and reference must share a 3D grid")
    out = {}
    for c in label_ids:
        gt = gt_mask == c
        gt_size = np.count_nonzero(gt)
        if gt_size == 0:
            continue
        pred = pred_mask == c
        pred_size = np.count_nonzero(pred)
        if pred_size == 0:
            out[int(c)] = dict(dsc=FN_PENALTY_DSC, nsd=FN_PENALTY_NSD,
                               hsd=FN_PENALTY_HSD_MM, nave=FN_PENALTY_NAVE)
            continue
        pred_t = _to_one_hot(pred, 1)
        gt_t = _to_one_hot(gt, 1)
        out[int(c)] = {
            "dsc": 2.0 * np.count_nonzero(pred & gt) / (pred_size + gt_size),
            "nsd": float(compute_metric("surface_dice", pred_t, gt_t, voxel_spacings=spacing)[0]),
            "hsd": float(compute_metric("hausdorff_distance", pred_t, gt_t, voxel_spacings=spacing)[0]),
            "nave": abs(pred_size - gt_size) / gt_size,
        }
    return out
'''+s[b:]
a=s.index('    Starter stub')
s=s[:a]+'''    """
    by_method: Dict[str, List[float]] = {}
    for site in site_method_metrics.values():
        methods = list(site)
        for metric in metrics:
            direction = -1 if metric in ("dsc", "nsd") else 1
            values = [direction * site[method][metric] for method in methods]
            for method, rank in zip(methods, rankdata(values, method="average")):
                by_method.setdefault(method, []).append(float(rank))
    return {method: float(np.mean(ranks)) for method, ranks in sorted(by_method.items())}
'''
p.write_text(s)
p=Path('fedrad/nnunet_pipeline/ensemble.py')
s=p.read_text().replace(' and "skip" not in d','').replace('else len(ensemble_dirs)','else 2')
s=s.replace('''            # Starter preserves upstream bug: uses all ensemble_dirs instead of model_combination!
            probs = [np.load(os.path.join(d, cname))["probabilities"] for d in ensemble_dirs]
            merged = ensemble_probability_maps(probs)
''','''            probs = []
            for directory in model_combination:
                with np.load(os.path.join(directory, cname)) as archive:
                    probs.append(archive["probabilities"])
            merged = np.mean(probs, axis=0, dtype=np.float32)
''')
p.write_text(s)
PY
# trajectory step 14
cat > ./fedrad_fingerprint.py <<'PY'
"""Federated training workflow and mergeable, voxel-free CT fingerprints."""

import base64
from collections import Counter
import json
import math
import shutil
from pathlib import Path
import zlib

import numpy as np

from fedrad.kaapana_federated.KaapanaFederatedTraining import (
    KaapanaFederatedTrainingBase,
    timeit,
)


def _pack(array, dtype):
    return base64.b64encode(zlib.compress(np.asarray(array, dtype=dtype).tobytes())).decode("ascii")


def _unpack(value, dtype):
    return np.frombuffer(zlib.decompress(base64.b64decode(value)), dtype=dtype)


def extract_site_fingerprint(cases, site_name="site", mode="estimate"):
    """Summarize geometry, foreground moments and fixed-width HU bin counts locally."""
    geometry = Counter()
    n, mean, m2 = 0, 0.0, 0.0
    mn, mx = float("inf"), float("-inf")
    foreground = []
    for case in cases:
        hu, obs = np.asarray(case["hu"]), np.asarray(case["obs"])
        spacing = tuple(case["spacing"])
        if (hu.ndim != 3 or hu.shape != obs.shape or not np.isfinite(hu).all()
                or len(spacing) != 3 or not np.isfinite(spacing).all() or min(spacing) <= 0):
            continue
        geometry[(*spacing, *hu.shape)] += 1
        values = hu[obs > 0].astype(np.float64)
        if not values.size:
            continue
        foreground.append(values)
        center = float(values.mean())
        delta = center - mean
        count = values.size
        m2 += float(np.square(values - center).sum()) + delta * delta * n * count / (n + count)
        mean += delta * count / (n + count)
        n += count
        mn = min(mn, float(values.min()))
        mx = max(mx, float(values.max()))

    rows = [(*row, count) for row, count in sorted(geometry.items())]
    fingerprint = {"site_name": site_name, "geometry": _pack(rows, "<f8")}
    if n:
        width = 2.0
        while mx / width - mn / width >= 511:
            width *= 2
        origin = math.floor(mn / width)
        bins = math.floor(mx / width) - origin + 1
        counts = np.zeros(bins, dtype=np.int64)
        for values in foreground:
            indices = np.floor(values / width).astype(np.int64) - origin
            counts += np.bincount(indices, minlength=bins)
        fingerprint["foreground_intensity_properties_per_channel"] = {
            "0": {"n": n, "mean": mean, "m2": m2, "mn": mn, "mx": mx,
                  "bin_width": width, "bin_origin": origin, "histogram": _pack(counts, "<u8")}
        }
    else:
        fingerprint["foreground_intensity_properties_per_channel"] = {}
    if len(json.dumps(fingerprint, indent=2, sort_keys=True).encode("utf-8")) > 8192:
        # Geometry is separable for target-spacing calculation. Encode its marginal
        # frequencies when a large cohort has many distinct combinations of axes.
        fingerprint.pop("geometry")
        marginals = [Counter() for _ in range(6)]
        for row, count in geometry.items():
            for axis, value in enumerate(row):
                marginals[axis][value] += count
        fingerprint["geometry_axes"] = [_pack(sorted(axis.items()), "<f8") for axis in marginals]
    if len(json.dumps(fingerprint, indent=2, sort_keys=True).encode("utf-8")) > 8192:
        raise ValueError("Site geometry exceeds the 8192-byte fingerprint budget")
    return fingerprint


def _geometry_rows(fingerprint):
    if "geometry" in fingerprint:
        for row in _unpack(fingerprint["geometry"], "<f8").reshape(-1, 7):
            for _ in range(int(row[-1])):
                yield row[:6]
    else:
        axes = []
        for encoded in fingerprint["geometry_axes"]:
            rows = _unpack(encoded, "<f8").reshape(-1, 2)
            axes.append(np.repeat(rows[:, 0], rows[:, 1].astype(int)))
        yield from zip(*axes)


def _pool_intensity(summaries):
    if not summaries:
        return dict(mean=-300., sd=150., mn=-800., mx=100.,
                    percentile_00_5=-700., median=-300., percentile_99_5=80.)
    n = sum(item["n"] for item in summaries)
    mean = math.fsum(item["n"] * item["mean"] for item in summaries) / n
    variance = math.fsum(item["m2"] + item["n"] * (item["mean"] - mean)**2
                         for item in summaries) / n
    mn = min(item["mn"] for item in summaries)
    mx = max(item["mx"] for item in summaries)

    # Finer local bins align exactly with the coarsest site's power-of-two grid.
    width = max(item["bin_width"] for item in summaries)
    histogram = Counter()
    for item in summaries:
        scale = int(width / item["bin_width"])
        for i, count in enumerate(_unpack(item["histogram"], "<u8")):
            if count:
                histogram[(i + item["bin_origin"]) // scale] += int(count)
    bins = sorted(histogram)
    cumulative = np.cumsum([histogram[i] for i in bins], dtype=np.int64)

    def estimate_rank(rank):
        if rank == 0:
            return mn
        if rank == n - 1:
            return mx
        index = int(np.searchsorted(cumulative, rank, side="right"))
        bucket = bins[index]
        return min(mx, max(mn, (bucket + 0.5) * width))

    def quantile(q):
        rank = q * (n - 1)
        low = math.floor(rank)
        fraction = rank - low
        return (1 - fraction) * estimate_rank(low) + fraction * estimate_rank(math.ceil(rank))

    return dict(mean=mean, sd=math.sqrt(variance), mn=mn, mx=mx,
                percentile_00_5=quantile(0.005), median=quantile(0.5), percentile_99_5=quantile(0.995))


class nnUNetFederatedTraining(KaapanaFederatedTrainingBase):
    def __init__(self, workflow_dir=None, backend=None):
        super().__init__(workflow_dir=workflow_dir, backend=backend)
        fed = self.remote_conf_data["federated_form"]
        workflow = self.remote_conf_data["workflow_form"]
        if self.federated_round_start == 0:
            training_rounds = int(fed["federated_total_rounds"])
            epochs, remainder = divmod(int(workflow["train_max_epochs"]), training_rounds)
            if remainder:
                raise ValueError("train_max_epochs has to be multiple of the training rounds")
            workflow["epochs_per_round"] = epochs
            fed["federated_total_rounds"] = training_rounds + 1
            workflow["prep_increment_step"] = "to_dataset_properties"
        workflow["fed_global_fingerprint"] = fed.get("global_fingerprint", "estimate")
        workflow["fed_num_clients"] = len(self.remote_sites)

    @timeit
    def update_data(self, federated_round, tmp_central_site_info):
        round_dir = Path(self.fl_working_dir) / str(federated_round)
        if federated_round == -2:
            files = sorted(round_dir.glob("*/nnunet-preprocess/**/dataset_fingerprint.json"))
            sites = [json.loads(path.read_text(encoding="utf-8")) for path in files]
            geometry = [row for site in sites for row in _geometry_rows(site)]
            spacings = [[float(value) for value in row[:3]] for row in geometry]
            shapes = [[int(value) for value in row[3:]] for row in geometry]
            summaries = [site["foreground_intensity_properties_per_channel"]["0"] for site in sites
                         if "0" in site["foreground_intensity_properties_per_channel"]]
            global_fp = {
                "spacings": spacings,
                "shapes_after_crop": shapes,
                "target_spacing": np.median(spacings, axis=0).tolist() if spacings else [1.5, 1.25, 1.25],
                "foreground_intensity_properties_per_channel": {"0": _pool_intensity(summaries)},
                "median_relative_size_after_cropping": 1.0,
            }
            payload = json.dumps(global_fp, indent=2, sort_keys=True)
            for path in files:
                path.write_text(payload, encoding="utf-8")
            (Path(self.fl_working_dir) / "global_dataset_fingerprint.json").write_text(payload, encoding="utf-8")
            return

        weights = self.load_model_weights(round_dir)
        workflow = self.remote_conf_data["workflow_form"]
        total = self.remote_conf_data["federated_form"]["federated_total_rounds"]
        final_download = workflow.get("final_round_download_only", True)
        if final_download and federated_round == total - 1:
            # The authoritative checkpoint was published to all sites before the
            # final download round. A stale echo must not change that model.
            site = next(iter(weights))
            self.download_server_checkpoint(federated_round, site, round_dir / site)
            source = round_dir / site / "nnunet-training"
            shutil.copytree(source, Path(self.workflow_dir) / "nnunet-training", dirs_exist_ok=True)
            return
        if self.aggregation_strategy == "fedavg" or federated_round == -1:
            processed = self.fed_avg(weights)
        elif self.aggregation_strategy == "feddc":
            processed = self.fed_dc(weights, federated_round)
        else:
            raise ValueError("Aggregation strategy must be 'fedavg' or 'feddc'.")

        common = self.fed_avg(weights) if self.aggregation_strategy == "feddc" else processed
        first = next(iter(common))
        self.global_checkpoint_weights = common[first]
        if (final_download and federated_round == total - 2) or federated_round == total - 1:
            processed = common
        self.save_model_weights(round_dir, processed)
        if federated_round == total - 1:
            shutil.copytree(round_dir / first / "nnunet-training", Path(self.workflow_dir) / "nnunet-training",
                            dirs_exist_ok=True)

    @timeit
    def on_wait_for_jobs_end(self, federated_round):
        fed = self.remote_conf_data["federated_form"]
        workflow = self.remote_conf_data["workflow_form"]
        if federated_round == -2:
            fed["skip_operators"] = list(dict.fromkeys(
                [op for op in fed["skip_operators"] if op != "nnunet-training"] + ["get-input-data", "seg-check"]
            ))
            workflow["prep_increment_step"] = "from_dataset_properties"
        elif federated_round == -1:
            fed["federated_operators"] = [op for op in fed["federated_operators"] if op != "nnunet-preprocess"]
            workflow["prep_increment_step"] = ""
        else:
            workflow["train_continue"] = True
PY
cp ./fedrad_fingerprint.py fedrad/nnunet_federated/run_nnunet_federated.py
# trajectory step 15
python3 - <<'PY'
from pathlib import Path
p=Path('fedrad/kaapana_federated/KaapanaFederatedTraining.py')
s=p.read_text().replace('import random\n','').replace('import numpy as np\n','').replace('from abc import ABC, abstractmethod','from abc import ABC, abstractmethod\nfrom pathlib import Path')
s=s.replace('                "args": [str(a) for a in args],\n                "kwargs": {k: str(v) for k, v in kwargs.items()},\n','')
s=s.replace('tar.extractall(dst_dir)','tar.extractall(dst_dir, filter="data")')
s=s.replace('        with open(conf_path, "r", encoding="utf-8") as f:\n            conf_data = json.load(f)','''        if not os.path.isfile(conf_path):
            candidates = [Path(workflow_dir) / "recovery_conf.json", Path(workflow_dir) / "conf" / "recovery_conf.json"]
            candidates.extend(sorted(Path(workflow_dir).glob("federated-operator/*/recovery_conf.json"),
                                     key=lambda path: int(path.parent.name), reverse=True))
            conf_path = next((path for path in candidates if path.is_file()), conf_path)
        with open(conf_path, "r", encoding="utf-8") as f:
            conf_data = json.load(f)
        if "external_schema_federated_form" not in conf_data and "workflow_form" in conf_data:
            wrapped = conf_data["workflow_form"]
            if "external_schema_federated_form" in wrapped:
                conf_data = wrapped''')
s=s.replace('            self.tmp_federated_site_info[sname] = {\n                "job_id":', '            self.tmp_federated_site_info[sname] = {\n                **self.tmp_federated_site_info[sname],\n                "job_id":')
a=s.index('        updated =')
b=s.index('    @timeit\n    def download_minio_objects',a)
s=s[:a]+'''        finished = 0
        for instance_name, tmp_site_info in self.tmp_federated_site_info.items():
            job = self.backend.get_job(tmp_site_info["job_id"])
            status = job["status"]
            tmp_site_info["status"] = status
            if status == "failed":
                raise ValueError(f"{instance_name} failed in round {federated_round}; resume with recovery_conf")
            if status == "finished":
                finished += 1
                tmp_site_info["before_previous_dag_run"] = job["conf_data"]["federated_form"]["from_previous_dag_run"]
                tmp_site_info["from_previous_dag_run"] = job["run_id"]
        quorum = min(2, len(self.remote_sites))
        if not quorum or finished < quorum:
            raise ValueError(f"Round {federated_round} has {finished} finished sites, below quorum {quorum}")

'''+s[b:]
a=s.index('        if federated_round > 0:',s.index('def download_minio'))
b=s.index('        current_federated_round_dir',a)
s=s[:a]+s[b:]
s=s.replace('            tmp_site_info["next_object_names"] = []\n','''            tmp_site_info["next_object_names"] = []
            if tmp_site_info.get("status", "finished") != "finished":
                continue
''',1)
a=s.index('            if previous_federated_round_dir is not None:')
b=s.index('    @abstractmethod',a)
s=s[:a]+s[b:]
a=s.index('        site_model_weights_dict =',s.index('    def load_model_weights'))
b=s.index('    def _save_model_weights',a)
s=s[:a]+'''        self.site_checkpoint_info = {}
        weights = collections.OrderedDict()
        for path in sorted(current_federated_round_dir.glob("*/nnunet-training/checkpoint_final.pth")):
            site = path.parent.parent.name
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            weights[site] = checkpoint.pop("network_weights")
            self.site_checkpoint_info[site] = checkpoint
        return weights

    def fed_avg(self, site_model_weights_dict=None):
        """Average the active clients, accounting for stale and class-specific updates."""
        weights = site_model_weights_dict
        if not weights:
            raise ValueError("No active checkpoints to aggregate")
        data_form = self.remote_conf_data.get("data_form", {})
        limit = data_form.get("dataset_limit")
        metadata = getattr(self, "site_checkpoint_info", {})
        sample_counts = {}
        for site in self.remote_sites:
            identifiers = next((dataset["identifiers"] for dataset in site.get("allowed_datasets", [])
                                if dataset["name"] == data_form.get("dataset_name")), [])
            sample_counts[site["instance_name"]] = len(identifiers) if limit is None else min(limit, len(identifiers))
        averaged = collections.OrderedDict()
        first = next(iter(weights.values()))
        for key, tensor in first.items():
            coefficients = {}
            parts = key.split(".")
            class_id = int(parts[1]) if parts[0] in ("class_heads", "direct_heads") and parts[1].isdigit() else None
            for site in weights:
                info = metadata.get(site, {})
                count = sample_counts.get(site, 1)
                staleness = max(0, int(info.get("staleness", 0)))
                reliability = info.get("class_reliability")
                coefficient = count / (1 + staleness)**2
                if reliability is not None and class_id is not None:
                    coefficient = count**0.5 * float(reliability[class_id]) / (1 + staleness)**2
                coefficients[site] = coefficient
            total = sum(coefficients.values())
            if not total:
                coefficients = {site: 1.0 for site in weights}
                total = len(weights)
            if tensor.is_floating_point() or tensor.is_complex():
                averaged[key] = sum(weights[site][key] * (factor / total)
                                    for site, factor in coefficients.items())
            else:
                averaged[key] = weights[max(coefficients, key=coefficients.get)][key].clone()
        return collections.OrderedDict((site, averaged) for site in weights)

    def fed_dc(self, site_model_weights_dict=None, federated_round=None):
        """Rotate active checkpoints deterministically on daisy-chaining rounds."""
        if federated_round % self.agg_rate == self.agg_rate - 1:
            return self.fed_avg(site_model_weights_dict)
        sites = list(site_model_weights_dict)
        if len(sites) >= 2 and federated_round % self.dc_rate == self.dc_rate - 1:
            offset = 1 + federated_round % (len(sites) - 1)
            return {site: site_model_weights_dict[sites[(index + offset) % len(sites)]]
                    for index, site in enumerate(sites)}
        return site_model_weights_dict.copy()

'''+s[b:]
s=s.replace('        os.remove(fname)\n','')
a=s.index('        for instance_name, tmp_site_info',s.index('    def upload_workflow'))
b=s.index('    @timeit\n    def on_wait_for_jobs_end',a)
s=s[:a]+'''        fed = self.remote_conf_data["federated_form"]
        final = fed["federated_total_rounds"] - 1
        if federated_round >= final:
            return
        bucket = self.remote_conf_data["project_form"]["s3_bucket"]
        key = self.client_network["fernet_key"]
        object_store = self.minioSession.get_client()
        name = "nnunet-preprocess" if federated_round == -2 else "nnunet-training"
        round_dir = Path(self.fl_working_dir) / str(federated_round)
        source = next(round_dir.glob(f"*/{name}"), None)
        if source is None:
            raise ValueError(f"No {name} updates for round {federated_round}")
        for instance_name, site_info in tmp_central_site_info.items():
            target = round_dir / instance_name / name
            if site_info.get("status", "finished") != "finished":
                shutil.copytree(source, target, dirs_exist_ok=True)
                if federated_round >= -1 and hasattr(self, "global_checkpoint_weights"):
                    self._save_model_weights(target / "checkpoint_final.pth", self.global_checkpoint_weights)
            elif not target.is_dir():
                raise FileNotFoundError(f"Missing {name} update for {instance_name}")
            archive = str(target.with_suffix(".tar"))
            self.apply_tar_action(archive, str(target))
            self.fernet_encryptfile(archive, key)
            object_store.fput_object(bucket, self._server_object(federated_round + 1, instance_name, name),
                                     archive, audit_key=key, expect_encrypted=True)

    def _server_object(self, round_number, site, operator):
        fed_dir = self.remote_conf_data["federated_form"]["federated_dir"]
        return f"{fed_dir}/{round_number}/{site}/from_server/{operator}.tar"

    def download_server_checkpoint(self, round_number, site, destination):
        archive = str(destination / "server_checkpoint.tar")
        bucket = self.remote_conf_data["project_form"]["s3_bucket"]
        self.minioSession.get_client().fget_object(
            bucket, self._server_object(round_number, site, "nnunet-training"), archive)
        self.fernet_decryptfile(archive, self.client_network["fernet_key"])
        self.apply_untar_action(archive, destination)
        Path(archive).unlink()

'''+s[b:]
a=s.index('        if self.run_in_parallel is False:',s.index('    def train_step'))
b=s.index('    def create_recovery_conf',a)
s=s[:a]+'''        self.distribute_jobs(federated_round=federated_round)
        self.wait_for_jobs(federated_round=federated_round)
        self.on_wait_for_jobs_end(federated_round=federated_round)
        self.central_steps(federated_round=federated_round, tmp_central_site_info=self.tmp_federated_site_info)
        self.create_recovery_conf(federated_round=federated_round)

'''+s[b:]
s=s.replace('''        with open(recovery_path, "w", encoding="utf-8") as jsonData:
            json.dump(recovery_conf, jsonData, indent=2, sort_keys=True, ensure_ascii=True)
''','''        payload = json.dumps(recovery_conf, indent=2, sort_keys=True)
        Path(recovery_path).write_text(payload, encoding="utf-8")
        latest = Path(self.fl_working_dir) / "recovery_conf.json"
        temporary = latest.with_suffix(".tmp")
        temporary.write_text(payload, encoding="utf-8")
        temporary.replace(latest)
''')
s=s.replace('candidates = [Path(workflow_dir) / "recovery_conf.json", Path(workflow_dir) / "conf" / "recovery_conf.json"]','''candidates = [Path(workflow_dir) / "recovery_conf.json", Path(workflow_dir) / "conf" / "recovery_conf.json",
                          Path(workflow_dir) / "federated-operator" / "recovery_conf.json"]''')
p.write_text(s)

p=Path('fedrad/runtime/experiment_runner.py')
s=p.read_text().replace('    LocalFederationBackend.register(str(wf_dir), backend)\n','')
s=s.replace('''            rec_objs = sorted(backend.store.audit_log["recovery_confs"])
''','''            fed_dir = trainer.remote_conf_data["federated_form"]["federated_dir"]
            bucket = trainer.remote_conf_data["project_form"]["s3_bucket"]
            store = backend.minio_session.get_client()
            rec_objs = sorted(
                (obj.object_name for obj in store.list_objects(bucket, fed_dir + "/", recursive=True)
                 if obj.object_name.endswith("/recovery_conf.json")),
                key=lambda name: int(name.split("/")[-2]),
            )
''').replace('backend.store.fget_object("fedrad-bucket", latest_rec_obj, str(rec_local))','store.fget_object(bucket, latest_rec_obj, str(rec_local))').replace('            LocalFederationBackend.register(str(rec_wf_dir), backend)\n','')
s=s.replace('    nii.to_filename(str(out_path))','    nii.set_data_dtype(np.uint8)\n    nii.to_filename(str(out_path))')
p.write_text(s)
PY
# trajectory step 19
python3 - <<'PY'
from pathlib import Path
p=Path('fedrad/runtime/ct_features.py')
s=p.read_text()
a=s.index('def extract_ct_features')
b=s.index('def resample_label_to_shape',a)
s=s[:a]+'''def _calibrate_hu(hu: np.ndarray) -> np.ndarray:
    """Fit air and soft-tissue reference peaks, then remove a smooth scanner ramp."""
    centers = np.arange(-1312., 721., 16.)
    hist, _ = np.histogram(hu, bins=centers)
    hist = ndimage.gaussian_filter1d(hist.astype(float), 1.4)
    centers = (centers[:-1] + centers[1:]) / 2

    def peak(low, high, fallback):
        indices = np.flatnonzero((centers >= low) & (centers <= high))
        idx = indices[np.argmax(hist[indices])]
        if hist[idx] < 0.006 * hu.size:
            return fallback
        core = np.abs(hu - centers[idx]) < 28
        return float(np.mean(hu[core])) if core.any() else centers[idx]

    air = peak(-1280, -795, -1000.)
    soft = peak(-95, 169, 50.)
    gain = np.clip((soft - air) / 1050., 0.78, 1.25)
    calibrated = (hu - soft) / gain + 50.
    axes = np.meshgrid(*(np.linspace(-1., 1., n, dtype=np.float32) for n in hu.shape), indexing="ij")
    # Interior soft tissue provides a second reference when the air envelope spans few slices.
    exterior = ndimage.binary_propagation(
        (calibrated < -880) & (np.maximum(abs(axes[1]), abs(axes[2])) > 0.93),
        mask=calibrated < -880,
    )
    use = (exterior & (calibrated < -905)) | (
        (np.abs(calibrated - 50) < 85) & ((abs(axes[1]) > 0.67) | (abs(axes[2]) > 0.70))
    )
    if use.sum() > 32:
        design = np.stack([np.ones_like(hu), *axes], axis=-1)[use]
        residual = calibrated[use] - np.where(exterior[use], -1000., 50.)
        fit, *_ = np.linalg.lstsq(design, residual, rcond=None)
        for axis, slope in zip(axes, np.clip(fit[1:], -110., 110.)):
            calibrated -= axis * slope
    return calibrated.astype(np.float32)


def _lung_envelope(lung, spacing):
    """Estimate a bilateral thoracic envelope from aerated lung and its reflection."""
    from scipy.spatial import ConvexHull, QhullError

    symmetric = lung | lung[:, :, ::-1]
    shell = symmetric & ~ndimage.binary_erosion(symmetric)
    mid = (lung.shape[2] - 1) / 2
    left = np.argwhere(shell & (np.arange(lung.shape[2]) <= mid))
    result = np.full(lung.shape, -8., dtype=np.float32)
    if len(left) < 8:
        return result
    try:
        hull = ConvexHull(left * spacing)
    except QhullError:
        return result
    z, y, x = np.ogrid[:lung.shape[0], :lung.shape[1], :lung.shape[2]]
    x = np.minimum(x, lung.shape[2] - 1 - x)
    result.fill(np.inf)
    for nz, ny, nx, offset in hull.equations:
        dist = -(nz * z * spacing[0] + ny * y * spacing[1] + nx * x * spacing[2] + offset)
        np.minimum(result, dist, out=result)
    return result


def extract_ct_features(
    hu: np.ndarray,
    spacing: Sequence[float],
    global_fp: Dict[str, Any],
) -> Tuple[np.ndarray, Tuple[int, int, int]]:
    """Extract native-grid attenuation and physical 3D context on a shared spacing scale."""
    vol = _calibrate_hu(np.asarray(hu, dtype=np.float32))
    orig_shape = vol.shape
    spacing = np.asarray(spacing, dtype=np.float64)
    target = np.asarray(get_target_spacing_from_fingerprint(global_fp))
    target_shape = np.maximum(1, np.rint((np.array(orig_shape) - 1) * spacing / target).astype(int) + 1)

    def smooth(values, mm):
        return ndimage.gaussian_filter(values.astype(np.float32), mm / spacing, mode="nearest")

    coarse = ndimage.zoom(vol, target_shape / vol.shape, order=1, mode="nearest")
    coarse = ndimage.gaussian_filter(coarse, 1.8 / target, mode="nearest")
    common_context = ndimage.zoom(coarse, np.asarray(vol.shape) / coarse.shape, order=1, mode="nearest")
    z, y, x = np.broadcast_arrays(*np.ogrid[:vol.shape[0], :vol.shape[1], :vol.shape[2]])
    z = (z / max(vol.shape[0] - 1, 1) - 0.5).astype(np.float32) * 2
    y = (y / max(vol.shape[1] - 1, 1) - 0.5).astype(np.float32) * 2
    lateral = abs((x / max(vol.shape[2] - 1, 1) - 0.5).astype(np.float32) * 2)

    lung = (vol > -895) & (vol < -280) & (abs(y) < 0.85) & (lateral < 0.83)
    # Remove disconnected exterior noise before fitting the thoracic envelope.
    components, count = ndimage.label(lung)
    if count:
        sizes = np.bincount(components.ravel())
        sizes[0] = 0
        lung = (components != 0) & (sizes[components] >= max(5, sizes.max() * 0.025))
    envelope = _lung_envelope(lung, spacing)
    lung_distance = ndimage.distance_transform_edt(~lung, sampling=spacing) if lung.any() else np.full(orig_shape, 10.)
    air = vol < -905
    outside_distance = ndimage.distance_transform_edt(~air, sampling=spacing)
    reflected_lung = smooth(lung[:, :, ::-1], 1.2)
    near = smooth(lung, 1.3)
    broader = smooth(lung, 2.5)
    dense = smooth((vol > -230) & (vol < 200), 1.5)
    ggo = smooth((vol > -640) & (vol < -245), 1.3)
    bone = smooth(vol > 240, 1.5)
    soft_residual = vol - smooth(vol, 1.4)
    texture = np.sqrt(smooth(soft_residual**2, 1.25))
    posterior = np.clip((y - 0.1) / 0.27, 0, 1)
    pleural = posterior * np.clip((lateral - 0.08) / 0.28, 0, 1)

    # Attenuation likelihoods are evaluated on the native grid. Surrounding lung,
    # contralateral lung and posterior location help distinguish fluid and soft tissue.
    prior_ggo = (3.8 - ((vol + 435.) / 108.)**2 + 1.3 * ggo
                 - 0.75 * np.maximum(-envelope, 0) - 1.0 * bone)
    prior_cons = (2.0 - ((vol + 28.) / 117.)**2 + 2.0 * near + 0.85 * reflected_lung
                  - 1.05 * np.maximum(-envelope, 0) - 1.0 * pleural
                  - 0.8 * bone - 0.55 * np.maximum(lung_distance - 2.5, 0))
    prior_pe = (0.1 - ((vol - 5.) / 86.)**2 + 2.0 * pleural + 2.3 * reflected_lung
                - 1.25 * np.maximum(-envelope - 0.6, 0) - 2.2 * (1 - pleural)
                - 0.7 * bone - 0.35 * np.maximum(lung_distance - 4., 0)
                - 1.0 * np.maximum(y - 0.64, 0) / 0.25)
    priors = [np.clip(prior, -14, 5) for prior in (prior_cons, prior_ggo, prior_pe)]
    features = [
        *priors, np.clip((vol + 400) / 400, -2, 2.5),
        (common_context + 450) / 400, (smooth(vol, 0.9) + 450) / 400,
        np.clip(texture / 240, 0, 2), near, broader, dense, ggo, bone,
        np.clip(envelope / 4, -2, 2), np.clip(lung_distance / 4, 0, 2.5),
        np.clip(outside_distance / 6, 0, 2.5), reflected_lung,
        pleural, y, lateral, abs(z), np.clip((vol[:, :, ::-1] + 450) / 400, -2, 2),
    ]
    return np.stack(features).astype(np.float32), orig_shape


'''+s[b:]
p.write_text(s)
PY
# trajectory step 20
cat > fedrad/runtime/seg_model.py <<'PY'
"""Deterministic, class-aware training for 3D thoracic CT segmentation."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np
import torch
from scipy import ndimage
from torch import nn
from torch.nn import functional as F

from fedrad.runtime.ct_features import extract_ct_features, resample_probs_to_shape


NUM_CLASSES = 4


class FedRad3DSegNet(nn.Module):
    """Independent pathology heads refine native HU and physical 3D features."""

    def __init__(self, c_in=21, hidden=24, n_classes=NUM_CLASSES):
        super().__init__()
        self.c_in = c_in
        self.hidden = hidden
        self.n_classes = n_classes
        self.class_heads = nn.ModuleList([
            nn.Sequential(nn.Linear(c_in, hidden), nn.SiLU(), nn.Linear(hidden, 1))
            for _ in range(n_classes - 1)
        ])
        self.direct_heads = nn.ModuleList([nn.Linear(c_in, 1) for _ in range(n_classes - 1)])
        for head, direct in zip(self.class_heads, self.direct_heads):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
            nn.init.zeros_(direct.weight)
            nn.init.zeros_(direct.bias)

    def class_logits(self, features, pathology):
        head = self.class_heads[pathology]
        direct = self.direct_heads[pathology]
        correction = head(features).squeeze(-1) + direct(features).squeeze(-1)
        return features[..., pathology] + 8.0 * torch.tanh(correction / 8.0)

    def forward(self, x):
        features = x.movedim(1, -1)
        foreground = [self.class_logits(features, c) for c in range(self.n_classes - 1)]
        return torch.stack([torch.zeros_like(foreground[0]), *foreground], dim=1)


def build_model_from_meta(meta: Optional[Dict[str, Any]] = None) -> FedRad3DSegNet:
    meta = meta or {}
    return FedRad3DSegNet(
        c_in=int(meta.get("c_in", 21)),
        hidden=int(meta.get("hidden", 24)),
        n_classes=int(meta.get("n_classes", NUM_CLASSES)),
    )


def _training_samples(features, labels, rng):
    """Repair attenuation-inconsistent labels and sample informative negatives."""
    rows = features.reshape(len(features), -1).T
    obs = np.asarray(labels).ravel()
    hu = rows[:, 3] * 400 - 400
    dense = (hu > -215) & (hu < 160)
    hazy = (hu > -645) & (hu < -245)
    tissue = (rows[:, 12] > -0.65) | (rows[:, 15] > 0.19)
    parenchymal = (obs == 1) | (obs == 2)
    corrected = np.zeros(obs.shape, dtype=np.uint8)
    corrected[parenchymal & tissue & dense] = 1
    corrected[parenchymal & hazy] = 2
    corrected[(obs == 3) & dense & (rows[:, 16] > 0.08)] = 3
    # Keep small fragments and give intact, attenuation-consistent annotations
    # greater influence during both training and federated averaging.
    samples, reliability = [], []
    shape = labels.shape
    for k in range(1, NUM_CLASSES):
        pos = np.flatnonzero(corrected == k)
        if pos.size:
            _, components = ndimage.label((corrected == k).reshape(shape))
            completeness = pos.size / (pos.size + 4 * components)
            annotated = np.count_nonzero(obs == k) if k == 3 else np.count_nonzero(parenchymal)
            consistency = np.count_nonzero(parenchymal & (corrected > 0)) if k != 3 else pos.size
            quality = completeness * (consistency / max(annotated, 1)) ** 0.5
        else:
            quality = 0.0
        reliability.append(float(quality))
        if pos.size == 0:
            samples.append(None)
            continue

        negative = corrected != k
        if k == 1:
            candidate = dense | (rows[:, 0] > -5)
        elif k == 2:
            candidate = hazy | (rows[:, 1] > -5)
        else:
            candidate = dense & ((rows[:, 2] > -6) | (rows[:, 16] > 0.2))
        hard = np.flatnonzero(negative & candidate)
        easy = np.flatnonzero(negative & ~candidate)

        def select(indices, limit):
            if indices.size > limit:
                return rng.choice(indices, size=limit, replace=False)
            return indices

        positive_rows = select(pos, 650)
        hard_rows = select(hard, 1350)
        easy_rows = select(easy, 180)
        indices = np.concatenate((positive_rows, hard_rows, easy_rows))
        target = (corrected[indices] == k).astype(np.float32)

        weight = np.ones(indices.size, dtype=np.float32)
        weight[:len(positive_rows)] = max(1.0, min(4., 400. / len(positive_rows)))
        strong_prior = rows[indices, k - 1] > (2.5 if k == 2 else 1.7)
        unannotated = obs[indices] == 0
        weight[(target == 0) & unannotated & strong_prior] = 0.28 if quality > 0.6 else 0.12
        if k == 1:
            possible_effusion = (rows[indices, 2] > 0) & (obs[indices] == 0)
            weight[possible_effusion] *= 0.25
        samples.append((rows[indices].astype(np.float16), target, weight))
    return samples, reliability


def prepare_site_cases(cases, global_fp, site_name="site"):
    """Precompute compact, class-stratified samples locally from each 3D volume."""
    rng = np.random.default_rng(913)
    prepared = []
    for case in cases:
        features, _ = extract_ct_features(case["hu"], case["spacing"], global_fp)
        samples, quality = _training_samples(features, case["obs"], rng)
        prepared.append({"case_id": case["case_id"], "samples": samples, "quality": quality})
    return prepared


def init_site_model(global_fp, site_name="site", seed=42):
    """Create identical initial heads at all sites so their updates can be averaged."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(719)
        net = build_model_from_meta()
    return {
        "network_weights": {k: v.detach().clone() for k, v in net.state_dict().items()},
        "model_meta": {"c_in": net.c_in, "hidden": net.hidden, "n_classes": net.n_classes},
        "site_name": site_name,
    }


def _train_on_prepared(net, prepared_cases, epochs, seed, lr):
    rng = np.random.default_rng(seed)
    net.train()
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.003)
    classes = []
    for k in range(NUM_CLASSES - 1):
        cohorts = [item["samples"][k] for item in prepared_cases if item["samples"][k] is not None]
        if cohorts:
            classes.append((k, *(np.concatenate(parts) for parts in zip(*cohorts))))
    if not classes or epochs <= 0:
        return 0.0
    for _ in range(int(epochs) * 4):
        optimizer.zero_grad()
        losses = []
        for k, samples, target, weights in classes:
            indices = rng.choice(len(target), size=min(2048, len(target)), replace=False)
            x = torch.from_numpy(samples[indices].astype(np.float32))
            y = torch.from_numpy(target[indices])
            w = torch.from_numpy(weights[indices])
            logits = net.class_logits(x, k)
            loss = F.binary_cross_entropy_with_logits(logits, y, weight=w, reduction="sum") / w.sum()
            losses.append(loss)
        loss = torch.stack(losses).mean()
        loss.backward()
        optimizer.step()
    return float(loss.detach())


def _site_reliability(prepared):
    values = []
    for k in range(NUM_CLASSES - 1):
        evidence = [case["quality"][k] for case in prepared if case["quality"][k] > 0]
        values.append(float(np.mean(evidence)) * min(1., len(evidence) / 3.)**0.45 if evidence else 0.0)
    return [*values, 0.0]


def local_train_round(checkpoint, prepared_cases, global_fp, site_name, federated_round,
                      epochs_per_round=5, seed=42):
    meta = checkpoint["model_meta"]
    net = build_model_from_meta(meta)
    net.load_state_dict(checkpoint["network_weights"])
    loss = _train_on_prepared(net, prepared_cases, epochs_per_round, seed, lr=0.009)
    updated = {
        "network_weights": {k: v.detach().clone() for k, v in net.state_dict().items()},
        "model_meta": meta,
        "site_name": site_name,
        "class_reliability": _site_reliability(prepared_cases),
    }
    return updated, {"loss/train": loss, "epoch": int(federated_round), "fold": 0}


def train_local_model(cases, global_fp, site_name, total_epochs=18, seed=42):
    prepared = prepare_site_cases(cases, global_fp, site_name=site_name)
    checkpoint = init_site_model(global_fp, site_name=site_name, seed=seed)
    updated, _ = local_train_round(checkpoint, prepared, global_fp, site_name, 0, total_epochs, seed)
    return updated


def predict_from_features(checkpoint, feats, orig_shape: Sequence[int]) -> np.ndarray:
    net = build_model_from_meta(checkpoint["model_meta"])
    net.load_state_dict(checkpoint["network_weights"])
    net.eval()
    with torch.inference_mode():
        probs = net(torch.from_numpy(feats[None]))[0].softmax(dim=0).numpy()
    return resample_probs_to_shape(probs, orig_shape)


def predict_volume_probs(checkpoint, hu, spacing, global_fp):
    feats, orig_shape = extract_ct_features(hu, spacing, global_fp)
    return predict_from_features(checkpoint, feats, orig_shape)
PY
python3 - <<'PY'
from pathlib import Path
p=Path('fedrad/kaapana_federated/KaapanaFederatedTraining.py')
s=p.read_text().replace('parts[0] in ("class_heads", "direct_heads") and parts[1].isdigit()', 'len(parts) > 1 and parts[0] in ("class_heads", "direct_heads") and parts[1].isdigit()')
p.write_text(s)
PY
# trajectory step 26
python3 - <<'PY'
from pathlib import Path
p=Path('fedrad/runtime/ct_features.py')
s=p.read_text()
a=s.index('    centers =',s.index('def _calibrate_hu'))
b=s.index('\n\ndef _lung_envelope',a)
s=s[:a]+'''    axes = np.meshgrid(*(np.linspace(-1., 1., n, dtype=np.float32) for n in hu.shape), indexing="ij")
    corner = (abs(axes[1]) > 0.72) & (abs(axes[2]) > 0.72)
    values = hu[corner]
    air = float(np.median(values)) if values.size else -1000.
    use = corner & (np.abs(hu - air) < 165.)
    corrected = hu.copy()
    if use.sum() > 24 and -1370 < air < -650:
        # Fit only reference air. This keeps dense lesions and dependent lung
        # gradients from influencing the beam-hardening correction.
        design = np.stack([np.ones_like(hu), *axes], axis=-1)[use]
        fit, *_ = np.linalg.lstsq(design, hu[use], rcond=None)
        for axis, slope in zip(axes, np.clip(fit[1:], -110., 110.)):
            corrected -= axis * slope
        air = float(fit[0])
    if not -1370 < air < -650:
        air = -1000.

    bins = np.arange(-160., 241., 8.)
    hist, _ = np.histogram(corrected, bins=bins)
    smooth = ndimage.gaussian_filter1d(hist.astype(float), 2.)
    peak = int(np.argmax(smooth))
    soft = (bins[peak] + bins[peak + 1]) / 2.
    if smooth[peak] < corrected.size * 0.003 or peak in (0, len(hist) - 1):
        soft = 50.
    gain = np.clip((soft - air) / 1050., 0.78, 1.25)
    return ((corrected - air) / gain - 1000.).astype(np.float32)
'''+s[b:]
p.write_text(s)
PY
# trajectory step 31
python3 - <<'PY'
from pathlib import Path
p=Path('fedrad/nnunet_pipeline/ensemble.py')
s=p.read_text().replace('import numpy as np\n','import numpy as np\nfrom scipy import ndimage\nfrom scipy.special import softmax\n')
s=s.replace('''    for d in sorted(inference_dirs):
        if os.path.exists(d):
            check_seg_info(d, global_seg_info)
''','''    for directory in sorted(str(path) for path in inference_dirs):
        if Path(directory).is_dir():
            check_seg_info(directory, global_seg_info)
''')
s=s.replace('''    case_names = sorted(p.name for p in Path(ensemble_dirs[0]).glob("*.npz"))

    for comb_idx, model_combination in enumerate(model_combinations):
        for cname in case_names:
''','''    directory_cases = {d: {path.name for path in Path(d).glob("*.npz")} for d in ensemble_dirs}
    case_names = set()

    for comb_idx, model_combination in enumerate(model_combinations):
        shared = set.intersection(*(directory_cases[d] for d in model_combination))
        case_names.update(shared)
        for cname in sorted(shared):
''').replace('"cases": case_names','"cases": sorted(case_names)')
a=s.index('def decode_segmentation_mask')
s=s[:a]+'''def decode_segmentation_mask(probs: np.ndarray, spacing: Sequence[float]) -> np.ndarray:
    """Use marker confidence and 3D component volume to suppress isolated spill."""
    spacing = np.asarray(spacing, dtype=float)
    volume_per_voxel = float(np.prod(spacing))
    scores = np.asarray(probs, dtype=np.float32)
    labels = np.argmax(scores, axis=0).astype(np.uint8)
    connectivity = ndimage.generate_binary_structure(3, 2)
    for pathology in range(1, 4):
        components, count = ndimage.label(labels == pathology, structure=connectivity)
        if count == 0:
            continue
        ids = np.arange(1, count + 1)
        volumes = np.bincount(components.ravel(), minlength=count + 1)[1:] * volume_per_voxel
        peaks = ndimage.maximum(scores[pathology], components, ids)
        means = ndimage.mean(scores[pathology], components, ids)
        evidence = volumes * np.maximum(means - 0.28, 0.025)
        reference = float(evidence.max())
        relative_floor = (0.075, 0.030, 0.11)[pathology - 1] * reference
        physical_floor = (15., 8., 24.)[pathology - 1]
        keep = (volumes >= physical_floor) & (evidence >= relative_floor)
        keep |= (volumes >= 2.5 * physical_floor) & (peaks >= 0.86)
        if not keep.any():
            strongest = int(np.argmax(evidence))
            keep[strongest] = peaks[strongest] >= 0.51 and volumes[strongest] >= 3.5
        discard = np.r_[False, ~keep]
        labels[discard[components]] = 0

    # Fill enclosed defects only when foreground is already supported by the
    # corresponding class probability. Single-voxel native boundaries are kept.
    for pathology in range(1, 4):
        region = labels == pathology
        holes = ndimage.binary_fill_holes(region) & (labels == 0)
        labels[holes & (scores[pathology] >= 0.18)] = pathology
    return labels


def specialize_predictions(
    fl_probs: np.ndarray,
    local_probs: np.ndarray,
    site_context: Optional[Dict[str, Any]] = None,
    spacing: Sequence[float] = (1.5, 1.25, 1.25),
) -> Tuple[np.ndarray, np.ndarray]:
    """Blend class log odds using local annotation support and calibration agreement."""
    context = site_context or {}
    local_checkpoint = context.get("local_ckpt", {})
    reliability = np.asarray(local_checkpoint.get("class_reliability", [0.6] * 3), dtype=np.float32)[:3]
    sample_count = context.get("num_training_cases", len(context.get("train_cases", ())))
    strength = min(1.0, sample_count / 12.0) if site_context else 0.5
    mix = (0.08 + 0.75 * strength) * np.clip(reliability, 0, 1)
    collaborative = np.log(np.clip(fl_probs, 1e-6, 1))
    local = np.log(np.clip(local_probs, 1e-6, 1))
    collaborative = collaborative[1:] - collaborative[:1]
    local = local[1:] - local[:1]
    weight = mix[:, None, None, None]
    # Bound extrapolation when a small local cohort disagrees at confident voxels.
    correction = local - collaborative
    bound = (2.0 + 4.0 * strength)
    logits = collaborative + weight * np.clip(correction, -bound, bound)
    spec_probs = softmax(np.concatenate((np.zeros_like(logits[:1]), logits)), axis=0)

    return spec_probs, decode_segmentation_mask(spec_probs, spacing)
'''
p.write_text(s)

p=Path('fedrad/runtime/experiment_runner.py')
s=p.read_text().replace('    extract_site_fingerprint,\n','').replace('predict_from_features, predict_volume_probs, train_local_model','predict_from_features, train_local_model')
s=s.replace('np.asarray(img_nii.get_fdata(), dtype=np.float32)','img_nii.get_fdata(dtype=np.float32, caching="unchanged")')
s=s.replace('np.rint(lbl_nii.get_fdata()).astype(np.int64)','np.asarray(lbl_nii.dataobj, dtype=np.uint8)')
s=s.replace('''            "train_cases": clean_train_cases[sname],
            "global_fp": global_fp,
            "local_ckpt": local_ckpts[sname],
            "fl_ckpt": fl_ckpt,''','''            "num_training_cases": len(clean_train_cases[sname]),
            "local_ckpt": local_ckpts[sname],''')
s=s.replace('''                "train_cases": heldout_train_cases[hname],
                "global_fp": global_fp,
                "local_ckpt": heldout_local_ckpts[hname],
                "fl_ckpt": fl_ckpt,''','''                "num_training_cases": len(heldout_train_cases[hname]),
                "local_ckpt": heldout_local_ckpts[hname],''')
s=s.replace('{"fl": p_fl, "ens_lo": p_ens_lo, "others": p_others}','{"fl": p_fl, "ens_lo": p_ens_lo}')
p.write_text(s)
PY
# trajectory step 37
python3 - <<'PY'
from pathlib import Path
p=Path('fedrad/runtime/ct_features.py')
s=p.read_text()
s=s.replace('''    dense = smooth((vol > -230) & (vol < 200), 1.5)
''','''    dense_mask = (vol > -235) & (vol < 190)
    dense = smooth(dense_mask, 1.5)
    dense_depth = ndimage.distance_transform_edt(dense_mask, sampling=spacing)
    dense_core = smooth(dense_depth >= 1.65, 1.25)
    # Medial soft tissue is often an elongated structure in the inferior-superior
    # direction. Compare through-plane continuity to in-plane support.
    dense_z = ndimage.gaussian_filter1d(dense_mask.astype(np.float32), 3.2 / spacing[0], axis=0)
    dense_xy = ndimage.gaussian_filter(dense_mask.astype(np.float32), [0., 1.65 / spacing[1], 1.65 / spacing[2]])
    horizontal_gap = np.minimum(
        ndimage.distance_transform_edt(~lung, sampling=[spacing[0] * 4, spacing[1] * 4, spacing[2]]),
        12.,
    )
''')
s=s.replace('''    prior_cons = (2.0 - ((vol + 28.) / 117.)**2 + 2.0 * near + 0.85 * reflected_lung
''','''    prior_cons = (0.8 - ((vol + 48.) / 112.)**2 + 1.7 * near + 0.85 * reflected_lung
                  + 1.5 * dense_xy - 1.65 * np.maximum(dense_z - dense_xy - 0.12, 0)
''')
s=s.replace('''        pleural, y, lateral, abs(z), np.clip((vol[:, :, ::-1] + 450) / 400, -2, 2),
''','''        pleural, y, lateral, abs(z), np.clip((vol[:, :, ::-1] + 450) / 400, -2, 2),
        np.clip(dense_depth / 4, 0, 2), dense_core, dense_z, dense_xy, horizontal_gap / 6,
''')
p.write_text(s)

p=Path('fedrad/runtime/seg_model.py')
s=p.read_text().replace('c_in=21','c_in=26').replace('meta.get("c_in", 21)','meta.get("c_in", 26)')
s=s.replace('''        if pos.size == 0:
            samples.append(None)
            continue

''','')
s=s.replace('''        hard_rows = select(hard, 1350)
        easy_rows = select(easy, 180)
''','''        hard_rows = select(hard, 1350 if pos.size else 500)
        easy_rows = select(easy, 180 if pos.size else 100)
''')
s=s.replace('''        weight[:len(positive_rows)] = max(1.0, min(4., 400. / len(positive_rows)))
''','''        if positive_rows.size:
            weight[:len(positive_rows)] = max(1.0, min(4., 400. / len(positive_rows)))
''')
s=s.replace('''        weight[(target == 0) & unannotated & strong_prior] = 0.28 if quality > 0.6 else 0.12
''','''        if pos.size:
            # Fragmented masks leave candidate tissue unlabeled. Keep credible
            # false positives in the loss at manually annotated sites.
            weight[(target == 0) & unannotated & strong_prior] = 0.65 if quality > 0.74 else 0.23
        else:
            weight *= 0.38
''')
s=s.replace('''        cohorts = [item["samples"][k] for item in prepared_cases if item["samples"][k] is not None]
        if cohorts:
''','''        cohorts = [item["samples"][k] for item in prepared_cases]
        if any(item["quality"][k] > 0 for item in prepared_cases):
''')
p.write_text(s)

p=Path('fedrad/nnunet_pipeline/ensemble.py')
s=p.read_text()
s=s.replace('''    connectivity = ndimage.generate_binary_structure(3, 2)
    for pathology in range(1, 4):
        components, count = ndimage.label(labels == pathology, structure=connectivity)
''','''    connectivity = ndimage.generate_binary_structure(3, 2)
    for pathology in range(1, 4):
        initial = labels == pathology
        components, count = ndimage.label(initial, structure=connectivity)
''')
s=s.replace('''        relative_floor = (0.075, 0.030, 0.11)[pathology - 1] * reference
        physical_floor = (15., 8., 24.)[pathology - 1]
        keep = (volumes >= physical_floor) & (evidence >= relative_floor)
        keep |= (volumes >= 2.5 * physical_floor) & (peaks >= 0.86)
''','''        relative_floor = (0.12, 0.035, 0.15)[pathology - 1] * reference
        physical_floor = (22., 8., 32.)[pathology - 1]
        depth = ndimage.distance_transform_edt(initial, sampling=spacing)
        core = ndimage.maximum(depth, components, ids)
        core_floor = max(1.25, float(np.min(spacing)) * 1.35)
        keep = (volumes >= physical_floor) & (evidence >= relative_floor)
        if pathology != 2:
            keep &= (core >= core_floor) | (volumes >= 85.0)
        keep |= (volumes >= 4 * physical_floor) & (peaks >= 0.89)
''')
p.write_text(s)
PY
# trajectory step 41
python3 - <<'PY'
from pathlib import Path
p=Path('fedrad/nnunet_federated/run_nnunet_federated.py')
s=p.read_text().replace('if self.federated_round_start == 0:', 'if "federated_round" not in fed:')
s=s.replace('''            epochs, remainder = divmod(int(workflow["train_max_epochs"]), training_rounds)
''','''            if training_rounds < 1:
                raise ValueError("At least one training round is required")
            epochs, remainder = divmod(int(workflow["train_max_epochs"]), training_rounds)
''')
s=s.replace('''    fingerprint = {"site_name": site_name, "geometry": _pack(rows, "<f8")}
''','''    fingerprint = {"site_name": str(site_name)[:128], "geometry": _pack(rows, "<f8")}
''')
s=s.replace('''    if len(json.dumps(fingerprint, indent=2, sort_keys=True).encode("utf-8")) > 8192:
        raise ValueError("Site geometry exceeds the 8192-byte fingerprint budget")
''','''        for budget in (128, 64, 32, 16, 8):
            if len(json.dumps(fingerprint, indent=2, sort_keys=True).encode("utf-8")) <= 8192:
                break
            # Bound extreme high-cardinality geometry by deterministic rank blocks.
            # Most cohorts transmit the original geometry or exact frequencies.
            axes = []
            for axis in marginals:
                entries = sorted(axis.items())
                values = np.array([item[0] for item in entries])
                cumulative = np.cumsum([item[1] for item in entries])
                boundaries = np.linspace(0, cumulative[-1], budget + 1, dtype=np.int64)
                widths = np.diff(boundaries)
                indices = np.searchsorted(cumulative, boundaries[:-1] + widths // 2, side="right")
                valid = (widths > 0) & (indices < len(values))
                axes.append(_pack(np.column_stack([values[indices[valid]], widths[valid]]), "<f8"))
            fingerprint["geometry_axes"] = axes
''')
p.write_text(s)

p=Path('fedrad/kaapana_federated/KaapanaFederatedTraining.py')
s=p.read_text().replace('        self.run_in_parallel = False\n','')
a=s.index('        conf_path = ',s.index('    def get_conf'))
b=s.index('        with open(conf_path',a)
s=s[:a]+'''        root = Path(workflow_dir)
        operator = root / os.getenv("OPERATOR_OUT_DIR", "federated-operator")
        candidates = [root / "recovery_conf.json", root / "conf" / "recovery_conf.json",
                      operator / "recovery_conf.json", root / "conf" / "conf.json"]
        candidates.extend(sorted(operator.glob("*/recovery_conf.json"),
                                 key=lambda path: int(path.parent.name), reverse=True))
        conf_path = next((path for path in candidates if path.is_file()), root / "conf" / "conf.json")
'''+s[b:]
s=s.replace('os.path.join(current_federated_round_dir, instance_name),','os.path.join(current_federated_round_dir, instance_name, "from_client") + "/",')
s=s.replace('''        for fname in sorted(current_federated_round_dir.rglob("checkpoint_final.pth")):
            modified_fname = str(fname).replace(str(current_federated_round_dir), "")
            site_name = modified_fname.split("/")[1]
            self._save_model_weights(str(fname), processed_site_model_weights_dict[site_name])
            last_fname = str(fname)
''','''        for site_name, weights in processed_site_model_weights_dict.items():
            path = current_federated_round_dir / site_name / "nnunet-training" / "checkpoint_final.pth"
            self._save_model_weights(path, weights)
            last_fname = str(path)
''')
s=s.replace('''        torch.save(checkpoint, str(fname))

    def save_model_weights''','''        destination = Path(fname)
        temporary = destination.with_suffix(".tmp")
        torch.save(checkpoint, temporary)
        temporary.replace(destination)

    def save_model_weights''')
s=s.replace('''        self.remote_sites = self.backend.get_remote_instances(instance_names)
        self.minioSession''','''        self.remote_sites = self.backend.get_remote_instances(instance_names)
        if any(site["fernet_key"] == "deactivated" for site in [self.client_network, *self.remote_sites]):
            raise ValueError("Federated tar transfers require authenticated encryption at every site")
        self.minioSession''')
p.write_text(s)

p=Path('fedrad/runtime/experiment_runner.py')
s=p.read_text()
s=s.replace('''    if (
        "federated_round" in trainer.remote_conf_data["federated_form"]
        and int(trainer.remote_conf_data["federated_form"]["federated_round"]) >= 0
    ):
        pass
    else:
        trainer.train_step(-2)
        trainer.train_step(-1)
''','''    last_round = int(trainer.remote_conf_data["federated_form"].get("federated_round", -3))
    for round_number in range(last_round + 1, 0):
        trainer.train_step(round_number)
''')
s=s.replace('''    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
''','''    if out_root.resolve() == reg_path.resolve() or out_root.resolve() in reg_path.resolve().parents:
        raise ValueError("Benchmark output must be separate from the input cohort")
    out_root.mkdir(parents=True, exist_ok=True)
    for name in ("clean_sites", "clean_heldout", "minio_store", "site_workers", "fl_workflow", "predictions"):
        directory = out_root / name
        if directory.is_dir():
            shutil.rmtree(directory)
''')
p.write_text(s)

p=Path('fedrad/nnunet_pipeline/seg_check.py')
s=p.read_text().replace('import shutil\n','import shutil\nimport struct\nimport zlib\n')
s=s.replace('''            destinations =''','''            destinations =''')
s=s.replace('''        except (OSError, ValueError, KeyError, TypeError, AttributeError, EOFError,
                OverflowError, nib.filebasedimages.ImageFileError) as exc:
''','''        except (OSError, ValueError, KeyError, TypeError, AttributeError, EOFError, IndexError,
                OverflowError, struct.error, zlib.error, nib.filebasedimages.ImageFileError,
                nib.spatialimages.HeaderDataError, nib.spatialimages.HeaderTypeError) as exc:
''')
s=s.replace('''                for source, dest in zip(staged, destinations):
                    os.replace(source, dest)
''','''                for source, dest in reversed(list(zip(staged, destinations))):
                    os.replace(source, dest)
''')
p.write_text(s)
PY
# trajectory step 44
python3 - <<'PY'
from pathlib import Path
p=Path('fedrad/runtime/experiment_runner.py')
s=p.read_text()
s=s.replace('''    trainer = nnUNetFederatedTraining(workflow_dir=str(wf_dir), backend=backend)

    # Preprocessing''','''    trainer = nnUNetFederatedTraining(workflow_dir=str(wf_dir), backend=backend)
    initial_fingerprint_path = Path(trainer.fl_working_dir) / "global_dataset_fingerprint.json"

    # Preprocessing''')
s=s.replace('''        wf_dir / "federated-operator" / "global_dataset_fingerprint.json",
        final_wf / "federated-operator" / "global_dataset_fingerprint.json",
''','''        initial_fingerprint_path,
        Path(trainer.fl_working_dir) / "global_dataset_fingerprint.json",
''')
s=s.replace('    clean_train_cases: Dict[str, List[Dict[str, Any]]] = {}','    clean_train_dirs: Dict[str, Path] = {}')
s=s.replace('''        cases = _load_clean_cases(clean_dir)
        clean_train_cases[sname] = cases
''','''        clean_train_dirs[sname] = clean_dir
''')
s=s.replace('''                        "identifiers": [c["case_id"] for c in cases],
''','''                        "identifiers": rep["accepted_cases"],
''')
s=s.replace('    heldout_train_cases: Dict[str, List[Dict[str, Any]]] = {}','    heldout_train_dirs: Dict[str, Path] = {}')
s=s.replace('''            heldout_train_cases[hname] = _load_clean_cases(clean_dir)
        else:
            heldout_train_cases[hname] = []
''','''            if rep["accepted_cases"]:
                heldout_train_dirs[hname] = clean_dir
''')
s=s.replace('cases=clean_train_cases[sname]','cases=_load_clean_cases(clean_train_dirs[sname])')
s=s.replace('''    for idx, hname in enumerate(heldout_sites):
        if heldout_train_cases[hname]:
            heldout_local_ckpts[hname] = train_local_model(
                cases=heldout_train_cases[hname],
                global_fp=global_fp,
                site_name=hname,
                total_epochs=local_epochs,
                seed=seed + 2000 + idx,
            )
''','''    for idx, (hname, clean_dir) in enumerate(heldout_train_dirs.items()):
        heldout_local_ckpts[hname] = train_local_model(
            cases=_load_clean_cases(clean_dir),
            global_fp=global_fp,
            site_name=hname,
            total_epochs=local_epochs,
            seed=seed + 2000 + idx,
        )
''')
s=s.replace('len(clean_train_cases[sname])','len(seg_check_reports[sname]["accepted_cases"])')
s=s.replace('len(heldout_train_cases[hname])','len(seg_check_reports[hname]["accepted_cases"])')
p.write_text(s)

p=Path('fedrad/nnunet_federated/run_nnunet_federated.py')
s=p.read_text().replace('''            fingerprint["geometry_axes"] = axes
    return fingerprint
''','''            fingerprint["geometry_axes"] = axes
    if len(json.dumps(fingerprint, indent=2, sort_keys=True).encode("utf-8")) > 8192:
        fingerprint.pop("site_name", None)
    return fingerprint
''')
p.write_text(s)

p=Path('fedrad/nnunet_pipeline/dice_evaluation.py')
s=p.read_text().replace('''            return {"dsc": 0.0, "nsd": 0.0, "hsd": FN_PENALTY_HSD_MM, "nave": FN_PENALTY_NAVE, "count": 0}
''','''            return {"dsc": None, "nsd": None, "hsd": None, "nave": None, "count": 0}
''')
s=s.replace('''        methods = list(site)
        for metric in metrics:
            direction = -1 if metric in ("dsc", "nsd") else 1
            values = [direction * site[method][metric] for method in methods]
''','''        for metric in metrics:
            methods = [method for method, values in site.items() if values.get(metric) is not None]
            direction = -1 if metric in ("dsc", "nsd") else 1
            values = [direction * site[method][metric] for method in methods]
''')
p.write_text(s)
PY
# trajectory step 51
python3 - <<'PY'
from pathlib import Path
p=Path('fedrad/kaapana_federated/KaapanaFederatedTraining.py')
s=p.read_text()
a=s.index('    @timeit\n    def distribute_jobs')
b=s.index('    @timeit\n    def wait_for_jobs',a)
s=s[:a]+'''    def _submit_site(self, site, round_number, info):
        fed = dict(self.remote_conf_data["federated_form"])
        fed.update(federated_round=round_number,
                   before_previous_dag_run=info.get("before_previous_dag_run"),
                   from_previous_dag_run=info.get("from_previous_dag_run"))
        workflow = dict(self.remote_conf_data["workflow_form"])
        if round_number == -1:
            workflow["prep_increment_step"] = "from_dataset_properties"
        conf = {**self.remote_conf_data, "federated_form": fed, "workflow_form": workflow}
        response = self.backend.submit_workflow_job(
            dag_id=fed["remote_dag_id"],
            conf_data=conf,
            username=self.local_conf_data["workflow_form"].get("username", "federated"),
            instance_names=[site],
            workflow_id=self.local_conf_data["workflow_form"].get("workflow_id", "wf-0"),
        )
        return response[0]["id"]

    @timeit
    def distribute_jobs(self, federated_round):
        self.remote_conf_data["federated_form"]["federated_round"] = federated_round
        for site_info in self.remote_sites:
            site = site_info["instance_name"]
            info = self.tmp_federated_site_info.setdefault(site, {})
            info["fernet_key"] = site_info["fernet_key"]
            if federated_round >= 0 and info.get("initialized") is False:
                bootstrap = self.backend.get_job(self._submit_site(site, -1, info))
                if bootstrap["status"] == "failed":
                    raise ValueError(f"{site} initialization failed; resume with recovery_conf")
                if bootstrap["status"] != "finished":
                    info.update(job_id=None, status=bootstrap["status"])
                    continue
                info.update(initialized=True, from_previous_dag_run=bootstrap["run_id"])
            info["job_id"] = self._submit_site(site, federated_round, info)

'''+s[b:]
s=s.replace('''            job = self.backend.get_job(tmp_site_info["job_id"])
            status = job["status"]
''','''            if tmp_site_info.get("job_id") is None:
                continue
            job = self.backend.get_job(tmp_site_info["job_id"])
            status = job["status"]
            if federated_round == -1:
                tmp_site_info["initialized"] = status == "finished"
''')
a=s.index('        next_federated_round_dir =',s.index('def download_minio_objects_to_workflow_dir'))
b=s.index('        for instance_name, tmp_site_info',a)
s=s[:a]+'''        local_round_dir = Path(self.fl_working_dir) / str(federated_round)
        if local_round_dir.is_dir():
            shutil.rmtree(local_round_dir)

'''+s[b:]
s=s.replace('''            tmp_site_info["file_paths"] = []
            tmp_site_info["next_object_names"] = []
''','')
s=s.replace('''                tmp_site_info["file_paths"].append(file_path)
                tmp_site_info["next_object_names"].append(
                    obj.object_name.replace(current_federated_round_dir, next_federated_round_dir)
                )
''','')
s=s.replace('''                coefficients = {site: 1.0 for site in weights}
                total = len(weights)
''','''                coefficients = {site: 1.0 / (1 + max(0, int(metadata.get(site, {}).get("staleness", 0))))**2
                                for site in weights}
                total = sum(coefficients.values())
''')
s=s.replace('''                k: tmp_site_info.get(k) for k in ["from_previous_dag_run", "before_previous_dag_run"]
''','''                k: tmp_site_info.get(k) for k in ("from_previous_dag_run", "before_previous_dag_run", "initialized")
''')
p.write_text(s)
PY
# trajectory step 53
python3 - <<'PY'
from pathlib import Path
p=Path('fedrad/runtime/ct_features.py')
s=p.read_text()
s=s.replace('''    coarse = ndimage.zoom(vol, target_shape / vol.shape, order=1, mode="nearest")
    coarse = ndimage.gaussian_filter(coarse, 1.8 / target, mode="nearest")
''','''    coarse = ndimage.zoom(vol, target_shape / vol.shape, order=1, mode="nearest")
    extent = (np.array(orig_shape) - 1) * spacing
    actual_spacing = np.divide(extent, target_shape - 1, out=target.copy(), where=target_shape > 1)
    coarse = ndimage.gaussian_filter(coarse, 1.8 / actual_spacing, mode="nearest")
''')
p.write_text(s)

p=Path('fedrad/kaapana_federated/KaapanaFederatedTraining.py')
s=p.read_text().replace('''            workflow["prep_increment_step"] = "from_dataset_properties"
        conf =''','''            workflow["prep_increment_step"] = "from_dataset_properties"
            workflow["train_continue"] = False
            fed["federated_operators"] = list(dict.fromkeys(["nnunet-preprocess", *fed["federated_operators"]]))
        conf =''')
p.write_text(s)
PY
# trajectory step 57
python3 - <<'PY'
from pathlib import Path
p=Path('fedrad/nnunet_pipeline/seg_check.py')
s=p.read_text()
a=s.index('def get_seg_info')
b=s.index('def create_metadata_json',a)
s=s[:a]+'''def _read_segment_encodings(input_nifti: str) -> Dict[int, str]:
    nifti_path = Path(input_nifti)
    stem = nifti_path.name.removesuffix(".nii.gz")
    candidates = [nifti_path.with_name(stem + ".json"), nifti_path.with_name(stem + "-meta.json")]
    if "--" in stem:
        candidates.append(nifti_path.with_name(stem.split("--")[-1] + "-meta.json"))
    metadata_path = next((path for path in candidates if path.is_file()), None)
    if metadata_path is None:
        sidecars = [path for path in nifti_path.parent.glob("*.json") if path.name != "model_combinations.json"]
        if len(sidecars) == 1 and len(list(nifti_path.parent.glob("*.nii.gz"))) == 1:
            metadata_path = sidecars[0]
        else:
            return {}

    with metadata_path.open(encoding="utf-8") as handle:
        metadata = json.load(handle)

    pairs = []
    if "segmentAttributes" in metadata:
        for entries in metadata["segmentAttributes"]:
            parts = [entries] if isinstance(entries, dict) else entries
            for part in parts:
                name = part.get("SegmentLabel") or part.get("TrackingIdentifier")
                if name is None or "labelID" not in part:
                    raise ValueError("invalid_segment_attributes")
                pairs.append((part["labelID"], name))
    elif "seg_info" in metadata:
        info = metadata["seg_info"]
        if isinstance(info, dict):
            pairs = [(code, name) for name, code in info.items()]
        else:
            pairs = [(entry["label_int"], entry["label_name"]) for entry in info]

    encodings = {}
    for raw_code, raw_name in pairs:
        code, name = int(raw_code), str(raw_name)
        if isinstance(raw_code, float) and raw_code != code:
            raise ValueError("noninteger_label_id")
        if code in encodings and encodings[code] != name:
            raise ValueError("ambiguous_label_id")
        encodings[code] = name
    return encodings


def get_seg_info(input_nifti: str) -> Optional[Dict[str, str]]:
    """Extract a label-name lookup from the segmentation sidecar."""
    encodings = _read_segment_encodings(input_nifti)
    return {name: str(code) for code, name in encodings.items()} or None


'''+s[b:]
s=s.replace('cfg = get_seg_info(str(seg_file))','cfg = _read_segment_encodings(str(seg_file))').replace('if cfg is None:', 'if not cfg:').replace('for label, code in cfg.items():','for code, label in cfg.items():').replace('remapped[raw == int(code)]','remapped[raw == code]')
p.write_text(s)
PY
