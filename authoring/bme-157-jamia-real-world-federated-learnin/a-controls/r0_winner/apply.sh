set -eu
cd /workspace
cat > fedrad/kaapana_federated/KaapanaFederatedTraining.py <<'END_R0_FILE'
"""Core federated training orchestration base class (offline local-backend edition)."""

import collections
import functools
import json
import os
import shutil
import tarfile
import time
import uuid
from abc import ABC, abstractmethod
from pathlib import Path

import torch

from fedrad.runtime.local_backend import (
    AuthenticatedTarCipher,
    DeleteObject,
    LocalFederationBackend,
)


def timeit(func):
    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):
        ts = time.time()
        x = func(self, *args, **kwargs)
        te = time.time()
        self.json_writer.append_data_dict(
            {
                "name": func.__name__,
                "execution_time": te - ts,
                "timestamp": time.time(),
            }
        )
        return x

    return wrapper


class JsonWriter(object):
    @staticmethod
    def _write_json(filename, data):
        with open(filename, "w", encoding="utf-8") as json_file:
            json.dump(data, json_file)

    @staticmethod
    def _load_json(filename):
        try:
            with open(filename, "r", encoding="utf-8") as json_file:
                workflow_data = json.load(json_file)
        except FileNotFoundError:
            workflow_data = []
        return workflow_data

    def __init__(self, log_dir) -> None:
        self.filename = os.path.join(log_dir, "fl_stats.json")
        os.makedirs(os.path.dirname(self.filename), exist_ok=True)

    def append_data_dict(self, data_dict):
        workflow_data = JsonWriter._load_json(self.filename)
        workflow_data.append(data_dict)
        JsonWriter._write_json(self.filename, workflow_data)


def minio_rmtree(minioClient, bucket_name, object_name):
    delete_object_list = [
        DeleteObject(x.object_name)
        for x in minioClient.list_objects(bucket_name, object_name, recursive=True)
    ]
    errors = minioClient.remove_objects(bucket_name, delete_object_list)
    for error in errors:
        raise NameError("Error occurred when deleting object", error)


class KaapanaFederatedTrainingBase(ABC):
    @staticmethod
    def fernet_encryptfile(filepath, key):
        AuthenticatedTarCipher.encrypt_file(filepath, key)

    @staticmethod
    def fernet_decryptfile(filepath, key):
        AuthenticatedTarCipher.decrypt_file(filepath, key)

    @staticmethod
    def apply_untar_action(src_filename, dst_dir):
        with tarfile.open(src_filename, "r:gz" if src_filename.endswith("gz") else "r") as tar:
            tar.extractall(dst_dir, filter="data")

    @staticmethod
    def apply_tar_action(dst_filename, src_dir):
        with tarfile.open(dst_filename, "w:gz" if dst_filename.endswith("gz") else "w") as tar:
            tar.add(src_dir, arcname=os.path.basename(src_dir))

    def get_conf(self, workflow_dir=None):
        root = Path(workflow_dir)
        operator = root / os.getenv("OPERATOR_OUT_DIR", "federated-operator")
        candidates = [root / "recovery_conf.json", root / "conf" / "recovery_conf.json",
                      operator / "recovery_conf.json", root / "conf" / "conf.json"]
        candidates.extend(sorted(operator.glob("*/recovery_conf.json"),
                                 key=lambda path: int(path.parent.name), reverse=True))
        conf_path = next((path for path in candidates if path.is_file()), root / "conf" / "conf.json")
        with open(conf_path, "r", encoding="utf-8") as f:
            conf_data = json.load(f)
        if "external_schema_federated_form" not in conf_data and "workflow_form" in conf_data:
            wrapped = conf_data["workflow_form"]
            if "external_schema_federated_form" in wrapped:
                conf_data = wrapped
        if "external_schema_federated_form" not in conf_data:
            conf_data["external_schema_federated_form"] = {}
        federated_folder = conf_data["external_schema_federated_form"].pop(
            "federated_folder",
            conf_data["external_schema_federated_form"]["remote_dag_id"],
        )
        federated_dir = conf_data["external_schema_federated_form"].get("federated_dir", self.federated_dir)
        if not federated_dir.startswith(federated_folder + "/"):
            conf_data["external_schema_federated_form"]["federated_dir"] = os.path.join(federated_folder, federated_dir)
        return conf_data

    def __init__(self, workflow_dir=None, backend: LocalFederationBackend = None):
        self.federated_dir = os.getenv("RUN_ID", str(uuid.uuid4()))
        self.workflow_dir = workflow_dir or os.getenv("WORKFLOW_DIR")
        assert self.workflow_dir is not None, "workflow_dir must be set"

        self.backend = backend or LocalFederationBackend.get_registered(self.workflow_dir)
        conf_data = self.get_conf(self.workflow_dir)

        self.remote_conf_data = {}
        self.local_conf_data = {}
        self.tmp_federated_site_info = {}
        for k, v in conf_data.items():
            if k.startswith("external_schema_"):
                self.remote_conf_data[k.replace("external_schema_", "")] = v
            elif k == "tmp_federated_site_info":
                self.tmp_federated_site_info = v
            elif k in ["client_job_id", "x_auth_token"]:
                pass
            elif k == "project_form":
                self.remote_conf_data["project_form"] = v
            else:
                self.local_conf_data[k] = v

        self.fl_working_dir = os.path.join(
            self.workflow_dir,
            os.getenv("OPERATOR_OUT_DIR", "federated-operator"),
        )
        os.makedirs(self.fl_working_dir, exist_ok=True)
        self.json_writer = JsonWriter(log_dir=self.fl_working_dir)

        self.client_network = self.backend.get_local_instance()

        if "instance_names" in self.remote_conf_data:
            instance_names = self.remote_conf_data["instance_names"]
        else:
            instance_names = []

        if "federated_form" in self.remote_conf_data and "federated_round" in self.remote_conf_data["federated_form"]:
            self.federated_round_start = int(self.remote_conf_data["federated_form"]["federated_round"]) + 1
        else:
            self.federated_round_start = 0

        self.remote_sites = self.backend.get_remote_instances(instance_names)
        if any(site["fernet_key"] == "deactivated" for site in [self.client_network, *self.remote_sites]):
            raise ValueError("Federated tar transfers require authenticated encryption at every site")
        self.minioSession = self.backend.minio_session

        self.aggregation_strategy = "fedavg"
        if "aggregation_strategy" in self.remote_conf_data.get("federated_form", {}):
            agg_cfg = self.remote_conf_data["federated_form"]["aggregation_strategy"]
            self.aggregation_strategy = agg_cfg["agg_strategy_method"]
            if self.aggregation_strategy == "feddc":
                self.agg_rate = int(agg_cfg["feddc_aggregation_rate"])
                self.dc_rate = int(agg_cfg["feddc_daisychaining_rate"])

    def _submit_site(self, site, round_number, info):
        fed = dict(self.remote_conf_data["federated_form"])
        fed.update(federated_round=round_number,
                   before_previous_dag_run=info.get("before_previous_dag_run"),
                   from_previous_dag_run=info.get("from_previous_dag_run"))
        workflow = dict(self.remote_conf_data["workflow_form"])
        if round_number == -1:
            workflow["prep_increment_step"] = "from_dataset_properties"
            workflow["train_continue"] = False
            fed["federated_operators"] = list(dict.fromkeys(["nnunet-preprocess", *fed["federated_operators"]]))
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

    @timeit
    def wait_for_jobs(self, federated_round):
        finished = 0
        for instance_name, tmp_site_info in self.tmp_federated_site_info.items():
            if tmp_site_info.get("job_id") is None:
                continue
            job = self.backend.get_job(tmp_site_info["job_id"])
            status = job["status"]
            if federated_round == -1:
                tmp_site_info["initialized"] = status == "finished"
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

    @timeit
    def download_minio_objects_to_workflow_dir(self, federated_round, tmp_central_site_info):
        project_bucket = self.remote_conf_data["project_form"]["s3_bucket"]
        current_federated_round_dir = os.path.join(
            self.remote_conf_data["federated_form"]["federated_dir"],
            str(federated_round),
        )
        local_round_dir = Path(self.fl_working_dir) / str(federated_round)
        if local_round_dir.is_dir():
            shutil.rmtree(local_round_dir)

        for instance_name, tmp_site_info in tmp_central_site_info.items():
            if tmp_site_info.get("status", "finished") != "finished":
                continue

            minio_client = self.minioSession.get_client()
            objects = minio_client.list_objects(
                project_bucket,
                os.path.join(current_federated_round_dir, instance_name, "from_client") + "/",
                recursive=True,
            )
            for obj in objects:
                if (
                    obj.is_dir
                    or not obj.object_name.endswith(".tar")
                    or os.path.basename(obj.object_name).replace(".tar", "")
                    not in self.remote_conf_data["federated_form"]["federated_operators"]
                    or "from_server" in obj.object_name
                ):
                    continue
                file_path = os.path.join(
                    self.fl_working_dir,
                    os.path.relpath(
                        obj.object_name,
                        self.remote_conf_data["federated_form"]["federated_dir"],
                    ),
                ).replace("/from_client", "")
                file_dir = os.path.dirname(file_path)
                os.makedirs(file_dir, exist_ok=True)
                minio_client.fget_object(project_bucket, obj.object_name, file_path)
                KaapanaFederatedTrainingBase.fernet_decryptfile(file_path, tmp_site_info["fernet_key"])
                KaapanaFederatedTrainingBase.apply_untar_action(file_path, file_dir)

    @abstractmethod
    @timeit
    def update_data(self, federated_round, tmp_central_site_info):
        pass

    def load_model_weights(self, current_federated_round_dir=None):
        """Load site checkpoints and return an OrderedDict mapping site_name -> network_weights."""
        self.site_checkpoint_info = {}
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
            class_id = int(parts[1]) if len(parts) > 1 and parts[0] in ("class_heads", "direct_heads") and parts[1].isdigit() else None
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
                coefficients = {site: 1.0 / (1 + max(0, int(metadata.get(site, {}).get("staleness", 0))))**2
                                for site in weights}
                total = sum(coefficients.values())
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

    def _save_model_weights(self, fname=None, model_weights=None):
        checkpoint = torch.load(str(fname), map_location=torch.device("cpu"), weights_only=False)
        checkpoint["network_weights"] = model_weights
        destination = Path(fname)
        temporary = destination.with_suffix(".tmp")
        torch.save(checkpoint, temporary)
        temporary.replace(destination)

    def save_model_weights(self, current_federated_round_dir=None, processed_site_model_weights_dict=None):
        last_fname = None
        for site_name, weights in processed_site_model_weights_dict.items():
            path = current_federated_round_dir / site_name / "nnunet-training" / "checkpoint_final.pth"
            self._save_model_weights(path, weights)
            last_fname = str(path)
        return last_fname

    @timeit
    def upload_workflow_dir_to_minio_object(self, federated_round, tmp_central_site_info):
        fed = self.remote_conf_data["federated_form"]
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

    @timeit
    def on_wait_for_jobs_end(self, federated_round):
        pass

    @timeit
    def central_steps(self, federated_round, tmp_central_site_info):
        self.download_minio_objects_to_workflow_dir(
            federated_round=federated_round, tmp_central_site_info=tmp_central_site_info
        )
        self.update_data(federated_round=federated_round, tmp_central_site_info=tmp_central_site_info)
        self.upload_workflow_dir_to_minio_object(
            federated_round=federated_round, tmp_central_site_info=tmp_central_site_info
        )

    @timeit
    def train_step(self, federated_round):
        self.distribute_jobs(federated_round=federated_round)
        self.wait_for_jobs(federated_round=federated_round)
        self.on_wait_for_jobs_end(federated_round=federated_round)
        self.central_steps(federated_round=federated_round, tmp_central_site_info=self.tmp_federated_site_info)
        self.create_recovery_conf(federated_round=federated_round)

    def create_recovery_conf(self, federated_round):
        self.tmp_federated_site_info = {
            instance_name: {
                k: tmp_site_info.get(k) for k in ("from_previous_dag_run", "before_previous_dag_run", "initialized")
            }
            for instance_name, tmp_site_info in self.tmp_federated_site_info.items()
        }
        recovery_conf = {
            "remote": False,
            "dag_id": os.getenv("DAG_ID", "nnunet-federated"),
            "instance_names": [instance_name for instance_name in self.tmp_federated_site_info],
            "workflow_form": {
                **self.local_conf_data,
                **{f"external_schema_{k}": v for k, v in self.remote_conf_data.items()},
                "tmp_federated_site_info": self.tmp_federated_site_info,
            },
        }
        recovery_path = os.path.join(self.fl_working_dir, str(federated_round), "recovery_conf.json")
        os.makedirs(os.path.dirname(recovery_path), exist_ok=True)
        payload = json.dumps(recovery_conf, indent=2, sort_keys=True)
        Path(recovery_path).write_text(payload, encoding="utf-8")
        latest = Path(self.fl_working_dir) / "recovery_conf.json"
        temporary = latest.with_suffix(".tmp")
        temporary.write_text(payload, encoding="utf-8")
        temporary.replace(latest)

        minio_recovery_path = os.path.join(
            self.remote_conf_data["federated_form"]["federated_dir"],
            str(federated_round),
            "recovery_conf.json",
        )
        minio_client = self.minioSession.get_client()
        minio_client.fput_object(
            self.remote_conf_data["project_form"]["s3_bucket"],
            minio_recovery_path,
            recovery_path,
        )

    @timeit
    def train(self):
        for federated_round in range(
            self.federated_round_start,
            self.remote_conf_data["federated_form"]["federated_total_rounds"],
        ):
            self.train_step(federated_round=federated_round)
            if federated_round > 0:
                previous_fl_working_round_dir = os.path.join(self.fl_working_dir, str(federated_round - 1))
                if os.path.isdir(previous_fl_working_round_dir):
                    shutil.rmtree(previous_fl_working_round_dir)

    def clean_up_minio(self):
        minio_client = self.minioSession.get_client()
        minio_rmtree(
            minio_client,
            self.remote_conf_data["project_form"]["s3_bucket"],
            self.remote_conf_data["federated_form"]["federated_dir"],
        )
END_R0_FILE
cat > fedrad/nnunet_federated/run_nnunet_federated.py <<'END_R0_FILE'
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
    fingerprint = {"site_name": str(site_name)[:128], "geometry": _pack(rows, "<f8")}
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
        for budget in (128, 64, 32, 16, 8):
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
    if len(json.dumps(fingerprint, indent=2, sort_keys=True).encode("utf-8")) > 8192:
        fingerprint.pop("site_name", None)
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
        if "federated_round" not in fed:
            training_rounds = int(fed["federated_total_rounds"])
            if training_rounds < 1:
                raise ValueError("At least one training round is required")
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
END_R0_FILE
cat > fedrad/nnunet_pipeline/dice_evaluation.py <<'END_R0_FILE'
"""Clinical 3D radiological segmentation evaluation (DSC, NSD @ 1mm, HSD [mm], NAVE) and multi-site ranking."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
import torch
from scipy.stats import rankdata
from monai.metrics import (
    DiceMetric,
    compute_average_surface_distance,
    compute_hausdorff_distance,
    compute_surface_dice,
)


FN_PENALTY_DSC = 0.0
FN_PENALTY_NSD = 0.0
FN_PENALTY_HSD_MM = 260.0
FN_PENALTY_NAVE = 20.0
NSD_TOLERANCE_MM = 1.0


def compute_normalized_average_volume_error(
    y_pred: torch.Tensor,
    y: torch.Tensor,
    include_background: bool = False,
) -> torch.Tensor:
    """Compute normalized average volume error |V_pred - V_gt| / V_gt per class."""
    if include_background:
        vox_pred = torch.sum(y_pred != 0, dim=(0, 2, 3, 4)).float()
        vox_gt = torch.sum(y != 0, dim=(0, 2, 3, 4)).float()
    else:
        vox_pred = torch.sum(y_pred[:, 1:] != 0, dim=(0, 2, 3, 4)).float()
        vox_gt = torch.sum(y[:, 1:] != 0, dim=(0, 2, 3, 4)).float()
    return torch.abs(vox_pred - vox_gt) / vox_gt


def compute_metric(
    metric_key: str,
    y_pred: torch.Tensor,
    y: torch.Tensor,
    include_background: bool = False,
    voxel_spacings: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Compute a 3D segmentation metric between one-hot tensors y_pred and y of shape (1, C, D, H, W)."""
    if metric_key == "mean_dice":
        return DiceMetric(include_background=include_background)(y_pred, y).numpy()[0]
    elif metric_key == "average_surface_distance":
        return compute_average_surface_distance(
            y_pred=y_pred, y=y, include_background=include_background, spacing=voxel_spacings
        ).numpy()[0]
    elif metric_key == "hausdorff_distance":
        return compute_hausdorff_distance(
            y_pred=y_pred, y=y, include_background=include_background, spacing=voxel_spacings
        ).numpy()[0]
    elif metric_key == "surface_dice":
        sp = [float(f) for f in voxel_spacings] if voxel_spacings is not None else None
        return compute_surface_dice(
            y_pred=y_pred,
            y=y,
            class_thresholds=[NSD_TOLERANCE_MM for _ in range(y.shape[1] - int(not include_background))],
            include_background=include_background,
            spacing=sp,
        ).numpy()[0]
    elif metric_key == "nave":
        return compute_normalized_average_volume_error(
            y_pred=y_pred, y=y, include_background=include_background, spacing=voxel_spacings
        ).numpy()
    else:
        raise ValueError(f"Unsupported metric_key: {metric_key}")


def _to_one_hot(mask: np.ndarray, max_label: int) -> torch.Tensor:
    oh = (np.arange(max_label + 1)[:, None, None, None] == mask[None, ...]).astype(np.float32)
    return torch.from_numpy(oh[None, ...])


def evaluate_case_arrays(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    spacing: Sequence[float],
    label_ids: Sequence[int] = (1, 2, 3),
) -> Dict[int, Dict[str, float]]:
    """Evaluate a single 3D predicted mask vs ground-truth mask across foreground classes."""
    if pred_mask.shape != gt_mask.shape or gt_mask.ndim != 3:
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


def evaluate_cohort_predictions(
    pred_paths: Dict[str, str],
    gt_paths: Dict[str, str],
    label_ids: Sequence[int] = (1, 2, 3),
) -> Dict[str, Any]:
    """Evaluate all paired 3D NIfTI predictions against ground truth and aggregate per-class and overall means."""
    per_case: Dict[str, Dict[int, Dict[str, float]]] = {}
    all_records: List[Dict[str, float]] = []
    by_class: Dict[int, List[Dict[str, float]]] = {int(c): [] for c in label_ids}

    for cid in sorted(gt_paths.keys()):
        gt_nii = nib.load(gt_paths[cid])
        pred_nii = nib.load(pred_paths[cid])
        gt_arr = np.rint(gt_nii.get_fdata()).astype(np.int64)
        pred_arr = np.rint(pred_nii.get_fdata()).astype(np.int64)
        spacing = tuple(float(z) for z in gt_nii.header.get_zooms()[:3])
        case_res = evaluate_case_arrays(pred_arr, gt_arr, spacing, label_ids=label_ids)
        per_case[cid] = case_res
        for c, vals in case_res.items():
            all_records.append(vals)
            by_class[int(c)].append(vals)

    def _agg(recs: List[Dict[str, float]]) -> Dict[str, float]:
        if not recs:
            return {"dsc": None, "nsd": None, "hsd": None, "nave": None, "count": 0}
        return {
            "dsc": float(np.nanmean([r["dsc"] for r in recs])),
            "nsd": float(np.nanmean([r["nsd"] for r in recs])),
            "hsd": float(np.nanmean([r["hsd"] for r in recs])),
            "nave": float(np.nanmean([r["nave"] for r in recs])),
            "count": len(recs),
        }

    return {
        "per_case": per_case,
        "per_class": {str(c): _agg(recs) for c, recs in by_class.items()},
        "overall": _agg(all_records),
    }


def compute_multi_site_ranking(
    site_method_metrics: Dict[str, Dict[str, Dict[str, float]]],
    metrics: Sequence[str] = ("dsc", "nsd", "hsd", "nave"),
) -> Dict[str, float]:
    """Compute average multi-site, multi-metric rank r across compared methods.

    site_method_metrics: {site_name: {method_name: {"dsc": ..., "nsd": ..., "hsd": ..., "nave": ...}}}
    """
    by_method: Dict[str, List[float]] = {}
    for site in site_method_metrics.values():
        for metric in metrics:
            methods = [method for method, values in site.items() if values.get(metric) is not None]
            direction = -1 if metric in ("dsc", "nsd") else 1
            values = [direction * site[method][metric] for method in methods]
            for method, rank in zip(methods, rankdata(values, method="average")):
                by_method.setdefault(method, []).append(float(rank))
    return {method: float(np.mean(ranks)) for method, ranks in sorted(by_method.items())}
END_R0_FILE
cat > fedrad/nnunet_pipeline/ensemble.py <<'END_R0_FILE'
"""Multi-model probability ensembling, model combination enumeration, and local-federated specialization."""

from __future__ import annotations

import itertools
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage
from scipy.special import softmax


def check_seg_info(inference_dir: str, global_seg_info: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Validate and group inference directories by matching seg_info.json label configurations."""
    seg_info_file = os.path.join(inference_dir, "seg_info.json")
    assert os.path.exists(seg_info_file), f"Missing seg_info.json in {inference_dir}"
    with open(seg_info_file, "r", encoding="utf-8") as f:
        new_seg_infos = json.load(f)
    assert "seg_info" in new_seg_infos

    new_dict = {}
    for entry in new_seg_infos["seg_info"]:
        new_dict[str(entry["label_name"])] = int(entry["label_int"])

    for existing in global_seg_info:
        if new_dict == existing["seg_info"]:
            existing["inference_dirs"].append(inference_dir)
            return global_seg_info

    global_seg_info.append(
        {
            "seg_file_path": seg_info_file,
            "inference_dirs": [inference_dir],
            "seg_info": new_dict,
        }
    )
    return global_seg_info


def ensemble_probability_maps(
    prob_maps: Sequence[np.ndarray],
    weights: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Weighted average of (C, D, H, W) probability maps."""
    assert len(prob_maps) > 0, "prob_maps must be non-empty"
    if weights is None:
        w = np.full(len(prob_maps), 1.0 / len(prob_maps), dtype=np.float32)
    else:
        w = np.asarray(weights, dtype=np.float32)
        s = float(w.sum())
        w = w / s if s > 0 else np.full(len(prob_maps), 1.0 / len(prob_maps), dtype=np.float32)
    out = np.zeros_like(prob_maps[0], dtype=np.float32)
    for wi, pm in zip(w, prob_maps):
        out += float(wi) * np.asarray(pm, dtype=np.float32)
    out = np.clip(out, 1e-6, 1.0)
    out /= out.sum(axis=0, keepdims=True)
    return out


def ensemble_model_combinations(
    inference_dirs: Sequence[str],
    output_dir: str,
    pred_min_combination: Optional[int] = None,
) -> Dict[str, Any]:
    """Enumerate valid model combinations and average their per-case `.npz` probability maps."""
    global_seg_info: List[Dict[str, Any]] = []
    for directory in sorted(str(path) for path in inference_dirs):
        if Path(directory).is_dir():
            check_seg_info(directory, global_seg_info)
    assert len(global_seg_info) > 0
    if len(global_seg_info) > 1:
        global_seg_info = sorted(global_seg_info, key=lambda k: len(k["inference_dirs"]), reverse=True)
    ensemble_dirs = global_seg_info[0]["inference_dirs"]
    assert len(ensemble_dirs) >= 2, "Need at least 2 compatible model directories"

    min_comb = pred_min_combination if pred_min_combination is not None else 2
    min_comb = max(2, int(min_comb))
    model_combinations: List[List[str]] = []
    for L in range(min_comb, len(ensemble_dirs) + 1):
        for subset in itertools.combinations(ensemble_dirs, L):
            model_combinations.append(list(subset))

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    directory_cases = {d: {path.name for path in Path(d).glob("*.npz")} for d in ensemble_dirs}
    case_names = set()

    for comb_idx, model_combination in enumerate(model_combinations):
        shared = set.intersection(*(directory_cases[d] for d in model_combination))
        case_names.update(shared)
        for cname in sorted(shared):
            probs = []
            for directory in model_combination:
                with np.load(os.path.join(directory, cname)) as archive:
                    probs.append(archive["probabilities"])
            merged = np.mean(probs, axis=0, dtype=np.float32)
            stem = cname.replace(".npz", "")
            np.savez_compressed(str(out_path / f"{stem}_combination_{comb_idx}.npz"), probabilities=merged)

    with open(out_path / "model_combinations.json", "w", encoding="utf-8") as f:
        json.dump(model_combinations, f, indent=2)
    return {"model_combinations": model_combinations, "cases": sorted(case_names)}


def decode_segmentation_mask(probs: np.ndarray, spacing: Sequence[float]) -> np.ndarray:
    """Use marker confidence and 3D component volume to suppress isolated spill."""
    spacing = np.asarray(spacing, dtype=float)
    volume_per_voxel = float(np.prod(spacing))
    scores = np.asarray(probs, dtype=np.float32)
    labels = np.argmax(scores, axis=0).astype(np.uint8)
    connectivity = ndimage.generate_binary_structure(3, 2)
    for pathology in range(1, 4):
        initial = labels == pathology
        components, count = ndimage.label(initial, structure=connectivity)
        if count == 0:
            continue
        ids = np.arange(1, count + 1)
        volumes = np.bincount(components.ravel(), minlength=count + 1)[1:] * volume_per_voxel
        peaks = ndimage.maximum(scores[pathology], components, ids)
        means = ndimage.mean(scores[pathology], components, ids)
        evidence = volumes * np.maximum(means - 0.28, 0.025)
        reference = float(evidence.max())
        relative_floor = (0.12, 0.035, 0.15)[pathology - 1] * reference
        physical_floor = (22., 8., 32.)[pathology - 1]
        depth = ndimage.distance_transform_edt(initial, sampling=spacing)
        core = ndimage.maximum(depth, components, ids)
        core_floor = max(1.25, float(np.min(spacing)) * 1.35)
        keep = (volumes >= physical_floor) & (evidence >= relative_floor)
        if pathology != 2:
            keep &= (core >= core_floor) | (volumes >= 85.0)
        keep |= (volumes >= 4 * physical_floor) & (peaks >= 0.89)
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
END_R0_FILE
cat > fedrad/nnunet_pipeline/seg_check.py <<'END_R0_FILE'
"""3D NIfTI segmentation metadata validation, label harmonization, and overlap checking."""

from __future__ import annotations

import json
import os
import shutil
import struct
import zlib
from tempfile import TemporaryDirectory
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np


CANONICAL_LABELS: Dict[str, int] = {
    "Clear Label": 0,
    "Cons": 1,
    "GGO": 2,
    "PE": 3,
}


def _read_segment_encodings(input_nifti: str) -> Dict[int, str]:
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


def create_metadata_json(new_labels_dict: Dict[str, int]) -> Dict[str, Any]:
    labels_copy = dict(new_labels_dict)
    if "Clear Label" not in labels_copy:
        labels_copy["Clear Label"] = 0
    metadata_dict: Dict[str, Any] = {"segmentAttributes": []}
    for label_key, int_encoding in sorted(labels_copy.items(), key=lambda kv: int(kv[1])):
        metadata_dict["segmentAttributes"].append(
            [
                {
                    "SegmentLabel": str(label_key),
                    "TrackingIdentifier": str(label_key),
                    "labelID": int(int_encoding),
                }
            ]
        )
    return metadata_dict


def check_transformations(
    current_config: Dict[str, str],
    global_labels_info: Dict[str, int],
    delete_non_target_labels: bool = True,
) -> Dict[int, Dict[str, Any]]:
    """Compute required integer label transformations to align current_config to global_labels_info."""
    transformations: Dict[int, Dict[str, Any]] = {}
    for label_key, int_encoding_raw in current_config.items():
        int_encoding = int(int_encoding_raw)
        if label_key not in global_labels_info:
            if delete_non_target_labels:
                transformations[int_encoding] = {"kind": "delete", "label_name": label_key}
        else:
            should_int_encoding = int(global_labels_info[label_key])
            if int_encoding != should_int_encoding:
                transformations[int_encoding] = {
                    "kind": "change",
                    "label_name": label_key,
                    "new_encoding": should_int_encoding,
                }
    return transformations


def check_overlap(
    gt_map: np.ndarray,
    new_map: np.ndarray,
    max_overlap_percentage: float = 0.001,
) -> Tuple[bool, float]:
    """Check binary voxel overlap percentage between existing merged mask and candidate mask."""
    overlap_count = np.count_nonzero((gt_map != 0) & (new_map != 0))
    overlap_pct = 100.0 * overlap_count / max(gt_map.size, 1)
    return overlap_pct > max_overlap_percentage, overlap_pct


def validate_and_harmonize_site(
    raw_site_dir: str,
    clean_site_dir: str,
    target_labels: Optional[Dict[str, int]] = None,
    max_overlap_percentage: float = 0.001,
    delete_non_target_labels: bool = True,
) -> Dict[str, Any]:
    """Validate raw site CT/mask series and write harmonized nnU-Net-style dataset directory.

    Expected raw_site_dir structure:
      raw_site_dir/
        <case_id>/
          ct/image.nii.gz
          seg/*.nii.gz  (+ sidecar *.json with segmentAttributes or seg_info)

    Writes to clean_site_dir:
      imagesTr/<case_id>_0000.nii.gz
      labelsTr/<case_id>.nii.gz
      labelsTr/<case_id>.json
      dataset.json
      global_seg_info.json
    """
    global_labels_info = dict(target_labels or CANONICAL_LABELS)
    raw_path = Path(raw_site_dir)
    clean_path = Path(clean_site_dir)
    img_out = clean_path / "imagesTr"
    lbl_out = clean_path / "labelsTr"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    accepted_cases: List[str] = []
    quarantined_cases: Dict[str, str] = {}

    case_dirs = sorted(p for p in raw_path.glob("*") if p.is_dir())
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
                cfg = _read_segment_encodings(str(seg_file))
                if not cfg:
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
                for code, label in cfg.items():
                    if label in global_labels_info:
                        remapped[raw == code] = global_labels_info[label]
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
                for source, dest in reversed(list(zip(staged, destinations))):
                    os.replace(source, dest)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, EOFError, IndexError,
                OverflowError, struct.error, zlib.error, nib.filebasedimages.ImageFileError,
                nib.spatialimages.HeaderDataError, nib.spatialimages.HeaderTypeError) as exc:
            quarantined_cases[cid] = f"{type(exc).__name__}: {exc}"
            for dest in destinations:
                dest.unlink(missing_ok=True)
        else:
            accepted_cases.append(cid)

    with open(clean_path / "global_seg_info.json", "w", encoding="utf-8") as f:
        json.dump(global_labels_info, f, indent=2, sort_keys=True)

    ds_labels = {"background": 0}
    for k, v in sorted(global_labels_info.items(), key=lambda kv: int(kv[1])):
        if int(v) != 0:
            ds_labels[k] = int(v)
    dataset_json = {
        "channel_names": {"0": "CT"},
        "labels": ds_labels,
        "file_ending": ".nii.gz",
        "numTraining": len(accepted_cases),
    }
    with open(clean_path / "dataset.json", "w", encoding="utf-8") as f:
        json.dump(dataset_json, f, indent=2, sort_keys=True)

    return {
        "accepted_cases": accepted_cases,
        "quarantined_cases": quarantined_cases,
        "global_seg_info": global_labels_info,
    }
END_R0_FILE
cat > fedrad/runtime/ct_features.py <<'END_R0_FILE'
"""3D CT physical-space resampling and multi-scale radiological feature extraction."""

from __future__ import annotations

from typing import Any, Dict, Sequence, Tuple

import numpy as np
from scipy import ndimage


def get_target_spacing_from_fingerprint(global_fp: Dict[str, Any]) -> Tuple[float, float, float]:
    """Compute synchronized target physical voxel spacing (sz, sy, sx) in mm from global fingerprint."""
    if "target_spacing" in global_fp and len(global_fp["target_spacing"]) == 3:
        return tuple(float(v) for v in global_fp["target_spacing"])
    spacings = global_fp.get("spacings", [])
    if not spacings:
        return (1.5, 1.25, 1.25)
    arr = np.asarray(spacings, dtype=np.float64)
    return tuple(float(np.median(arr[:, ax])) for ax in range(3))


def _calibrate_hu(hu: np.ndarray) -> np.ndarray:
    """Fit air and soft-tissue reference peaks, then remove a smooth scanner ramp."""
    axes = np.meshgrid(*(np.linspace(-1., 1., n, dtype=np.float32) for n in hu.shape), indexing="ij")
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
    extent = (np.array(orig_shape) - 1) * spacing
    actual_spacing = np.divide(extent, target_shape - 1, out=target.copy(), where=target_shape > 1)
    coarse = ndimage.gaussian_filter(coarse, 1.8 / actual_spacing, mode="nearest")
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
    dense_mask = (vol > -235) & (vol < 190)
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
    prior_cons = (0.8 - ((vol + 48.) / 112.)**2 + 1.7 * near + 0.85 * reflected_lung
                  + 1.5 * dense_xy - 1.65 * np.maximum(dense_z - dense_xy - 0.12, 0)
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
        np.clip(dense_depth / 4, 0, 2), dense_core, dense_z, dense_xy, horizontal_gap / 6,
    ]
    return np.stack(features).astype(np.float32), orig_shape


def resample_label_to_shape(label: np.ndarray, target_shape: Sequence[int]) -> np.ndarray:
    """Nearest-neighbor resample a 3D integer label volume to target_shape."""
    lbl = np.asarray(label, dtype=np.int64)
    tgt = tuple(int(x) for x in target_shape)
    if lbl.shape == tgt:
        return lbl
    zf = [t / s for t, s in zip(tgt, lbl.shape)]
    return ndimage.zoom(lbl, zoom=zf, order=0).astype(np.int64)


def resample_probs_to_shape(probs: np.ndarray, target_shape: Sequence[int]) -> np.ndarray:
    """Linearly resample a 4D (C, D, H, W) probability map back to native 3D target_shape."""
    tgt = tuple(int(x) for x in target_shape)
    if probs.shape[1:] == tgt:
        out = np.clip(probs.astype(np.float32), 1e-6, 1.0)
        out /= out.sum(axis=0, keepdims=True)
        return out
    zf = [t / s for t, s in zip(tgt, probs.shape[1:])]
    out = np.stack([ndimage.zoom(probs[c], zoom=zf, order=1) for c in range(probs.shape[0])], axis=0)
    out = np.clip(out.astype(np.float32), 1e-6, 1.0)
    out /= out.sum(axis=0, keepdims=True)
    return out
END_R0_FILE
cat > fedrad/runtime/experiment_runner.py <<'END_R0_FILE'
"""End-to-end 3-scenario multi-site clinical federated learning benchmark runner."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import torch

from fedrad.nnunet_federated.run_nnunet_federated import (
    nnUNetFederatedTraining,
)
from fedrad.nnunet_pipeline.dice_evaluation import (
    compute_multi_site_ranking,
    evaluate_cohort_predictions,
)
from fedrad.nnunet_pipeline.ensemble import (
    decode_segmentation_mask,
    ensemble_probability_maps,
    specialize_predictions,
)
from fedrad.nnunet_pipeline.seg_check import (
    CANONICAL_LABELS,
    validate_and_harmonize_site,
)
from fedrad.runtime.ct_features import extract_ct_features
from fedrad.runtime.local_backend import LocalFederationBackend
from fedrad.runtime.seg_model import predict_from_features, train_local_model


def _load_clean_cases(clean_dir: Path) -> List[Dict[str, Any]]:
    cases = []
    for img_path in sorted((clean_dir / "imagesTr").glob("*_0000.nii.gz")):
        cid = img_path.name.replace("_0000.nii.gz", "")
        lbl_path = clean_dir / "labelsTr" / f"{cid}.nii.gz"
        if not lbl_path.exists():
            continue
        img_nii = nib.load(str(img_path))
        lbl_nii = nib.load(str(lbl_path))
        cases.append(
            {
                "case_id": cid,
                "hu": img_nii.get_fdata(dtype=np.float32, caching="unchanged"),
                "obs": np.asarray(lbl_nii.dataobj, dtype=np.uint8),
                "spacing": tuple(float(z) for z in img_nii.header.get_zooms()[:3]),
                "affine": img_nii.affine,
            }
        )
    return cases


def _load_test_cases(test_dir: Path) -> List[Dict[str, Any]]:
    cases = []
    for img_path in sorted((test_dir / "imagesTs").glob("*_0000.nii.gz")):
        cid = img_path.name.replace("_0000.nii.gz", "")
        gt_path = test_dir / "labelsTs" / f"{cid}.nii.gz"
        img_nii = nib.load(str(img_path))
        cases.append(
            {
                "case_id": cid,
                "hu": img_nii.get_fdata(dtype=np.float32, caching="unchanged"),
                "spacing": tuple(float(z) for z in img_nii.header.get_zooms()[:3]),
                "affine": img_nii.affine,
                "header": img_nii.header,
                "gt_path": str(gt_path),
            }
        )
    return cases


def _save_pred_nifti(mask: np.ndarray, affine: np.ndarray, header: Any, out_path: Path) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nii = nib.Nifti1Image(np.asarray(mask, dtype=np.int16), affine, header)
    nii.set_data_dtype(np.uint8)
    nii.to_filename(str(out_path))
    return str(out_path)


def build_initial_federation_conf(
    site_names: List[str],
    federated_dir: str,
    total_training_rounds: int = 5,
    epochs_per_round: int = 5,
    agg_strategy: str = "fedavg",
    feddc_dc_rate: int = 1,
    feddc_agg_rate: int = 3,
    global_fingerprint_mode: str = "estimate",
) -> Dict[str, Any]:
    """Construct a Kaapana-compatible conf.json dictionary for nnUNetFederatedTraining."""
    agg_cfg: Dict[str, Any] = {"agg_strategy_method": agg_strategy}
    if agg_strategy == "feddc":
        agg_cfg["feddc_daisychaining_rate"] = int(feddc_dc_rate)
        agg_cfg["feddc_aggregation_rate"] = int(feddc_agg_rate)

    return {
        "workflow_form": {
            "username": "federated",
            "workflow_id": f"wf-{federated_dir}",
        },
        "project_form": {
            "s3_bucket": "fedrad-bucket",
        },
        "external_schema_instance_names": list(site_names),
        "external_schema_data_form": {
            "dataset_name": "lung-pathology-ct",
        },
        "external_schema_workflow_form": {
            "train_max_epochs": int(total_training_rounds * epochs_per_round),
            "final_round_download_only": True,
        },
        "external_schema_federated_form": {
            "remote_dag_id": "nnunet-training",
            "federated_dir": federated_dir,
            "federated_total_rounds": int(total_training_rounds),
            "global_fingerprint": global_fingerprint_mode,
            "federated_operators": ["nnunet-preprocess", "nnunet-training"],
            "skip_operators": ["nnunet-training"],
            "aggregation_strategy": agg_cfg,
        },
    }


def run_federated_workflow(
    workflow_dir: Path,
    backend: LocalFederationBackend,
    conf_data: Dict[str, Any],
    max_recovery_attempts: int = 2,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Run nnUNetFederatedTraining (rounds -2, -1, 0..T) with automatic recovery_conf.json restart on site crash."""
    wf_dir = Path(workflow_dir)
    (wf_dir / "conf").mkdir(parents=True, exist_ok=True)
    with open(wf_dir / "conf" / "conf.json", "w", encoding="utf-8") as f:
        json.dump(conf_data, f, indent=2, sort_keys=True)

    trainer = nnUNetFederatedTraining(workflow_dir=str(wf_dir), backend=backend)
    initial_fingerprint_path = Path(trainer.fl_working_dir) / "global_dataset_fingerprint.json"

    # Preprocessing & initialization rounds
    last_round = int(trainer.remote_conf_data["federated_form"].get("federated_round", -3))
    for round_number in range(last_round + 1, 0):
        trainer.train_step(round_number)

    recovery_used = False
    attempts = 0
    while True:
        try:
            trainer.train()
            break
        except ValueError as exc:
            attempts += 1
            if attempts > max_recovery_attempts or "recovery_conf" not in str(exc):
                raise
            # Locate latest recovery_conf.json persisted in LocalObjectStore
            fed_dir = trainer.remote_conf_data["federated_form"]["federated_dir"]
            bucket = trainer.remote_conf_data["project_form"]["s3_bucket"]
            store = backend.minio_session.get_client()
            rec_objs = sorted(
                (obj.object_name for obj in store.list_objects(bucket, fed_dir + "/", recursive=True)
                 if obj.object_name.endswith("/recovery_conf.json")),
                key=lambda name: int(name.split("/")[-2]),
            )
            if not rec_objs:
                raise
            latest_rec_obj = rec_objs[-1]
            rec_local = wf_dir / f"downloaded_recovery_{attempts}.json"
            store.fget_object(bucket, latest_rec_obj, str(rec_local))
            with open(rec_local, "r", encoding="utf-8") as f:
                rec_payload = json.load(f)

            rec_wf_dir = wf_dir / f"recovery_run_{attempts}"
            (rec_wf_dir / "conf").mkdir(parents=True, exist_ok=True)
            with open(rec_wf_dir / "conf" / "conf.json", "w", encoding="utf-8") as f:
                json.dump(rec_payload["workflow_form"], f, indent=2, sort_keys=True)
            trainer = nnUNetFederatedTraining(workflow_dir=str(rec_wf_dir), backend=backend)
            recovery_used = True

    final_wf = Path(trainer.workflow_dir)
    final_ckpt_path = final_wf / "nnunet-training" / "checkpoint_final.pth"
    assert final_ckpt_path.exists(), f"Final FL checkpoint missing at {final_ckpt_path}"
    final_ckpt = torch.load(str(final_ckpt_path), map_location="cpu", weights_only=False)

    # Load global dataset fingerprint produced in round -2
    fp_candidates = [
        initial_fingerprint_path,
        Path(trainer.fl_working_dir) / "global_dataset_fingerprint.json",
    ]
    global_fp = None
    for cand in fp_candidates:
        if cand.exists():
            with open(cand, "r", encoding="utf-8") as f:
                global_fp = json.load(f)
            break
    if global_fp is None:
        raise FileNotFoundError("Missing global_dataset_fingerprint.json after round -2")

    return final_ckpt, global_fp, {"recovery_used": recovery_used, "recovery_attempts": attempts}


def run_three_scenario_benchmark(
    regime_dir: str,
    work_dir: str,
    seed: int = 42,
    backend_factory: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run the full 3-scenario clinical federated radiology benchmark on a regime directory.

    regime_dir layout:
      manifest.json
      sites/<site_name>/train_raw/<case_id>/{ct/*.nii.gz, seg/*.nii.gz + *.json}
      sites/<site_name>/test/{imagesTs/*_0000.nii.gz, labelsTs/*.nii.gz}
      heldout/<site_name>/train_raw/<case_id>/{...}
      heldout/<site_name>/test/{imagesTs/*_0000.nii.gz, labelsTs/*.nii.gz}
    """
    torch.set_num_threads(2)
    reg_path = Path(regime_dir)
    out_root = Path(work_dir)
    if out_root.resolve() == reg_path.resolve() or out_root.resolve() in reg_path.resolve().parents:
        raise ValueError("Benchmark output must be separate from the input cohort")
    out_root.mkdir(parents=True, exist_ok=True)
    for name in ("clean_sites", "clean_heldout", "minio_store", "site_workers", "fl_workflow", "predictions"):
        directory = out_root / name
        if directory.is_dir():
            shutil.rmtree(directory)

    with open(reg_path / "manifest.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)

    participating_sites: List[str] = list(manifest["participating_sites"])
    heldout_sites: List[str] = list(manifest.get("heldout_sites", []))
    total_rounds = int(manifest.get("total_training_rounds", 5))
    epochs_per_round = int(manifest.get("epochs_per_round", 5))
    agg_strategy = str(manifest.get("aggregation_strategy", "fedavg"))
    feddc_dc_rate = int(manifest.get("feddc_daisychaining_rate", 1))
    feddc_agg_rate = int(manifest.get("feddc_aggregation_rate", 3))
    fault_schedule = manifest.get("fault_schedule", {})

    # Stage 1: Data validation & label harmonization via seg_check
    seg_check_reports: Dict[str, Any] = {}
    site_specs = []
    clean_train_dirs: Dict[str, Path] = {}

    for idx, sname in enumerate(participating_sites):
        raw_dir = reg_path / "sites" / sname / "train_raw"
        clean_dir = out_root / "clean_sites" / sname
        rep = validate_and_harmonize_site(
            str(raw_dir),
            str(clean_dir),
            target_labels=CANONICAL_LABELS,
            max_overlap_percentage=float(manifest.get("max_overlap_percentage", 0.001)),
            delete_non_target_labels=True,
        )
        seg_check_reports[sname] = rep
        clean_train_dirs[sname] = clean_dir
        site_specs.append(
            {
                "instance_name": sname,
                "fernet_key": f"site-key-{sname}-{seed}",
                "allowed_datasets": [
                    {
                        "name": "lung-pathology-ct",
                        "identifiers": rep["accepted_cases"],
                    }
                ],
                "train_dir": str(clean_dir),
                "work_dir": str(out_root / "site_workers" / sname),
                "site_index": idx,
            }
        )

    heldout_train_dirs: Dict[str, Path] = {}
    for hname in heldout_sites:
        raw_dir = reg_path / "heldout" / hname / "train_raw"
        clean_dir = out_root / "clean_heldout" / hname
        if raw_dir.exists():
            rep = validate_and_harmonize_site(
                str(raw_dir),
                str(clean_dir),
                target_labels=CANONICAL_LABELS,
                max_overlap_percentage=float(manifest.get("max_overlap_percentage", 0.001)),
                delete_non_target_labels=True,
            )
            seg_check_reports[hname] = rep
            if rep["accepted_cases"]:
                heldout_train_dirs[hname] = clean_dir

    # Stage 2: Federated Training via vendored nnUNetFederatedTraining + KaapanaFederatedTrainingBase
    store_dir = str(out_root / "minio_store")
    if backend_factory is not None:
        backend = backend_factory(store_dir=store_dir, site_specs=site_specs, fault_schedule=fault_schedule, seed=seed)
    else:
        backend = LocalFederationBackend(
            store_dir=store_dir,
            site_specs=site_specs,
            server_key=f"server-key-{seed}",
            fault_schedule=fault_schedule,
            seed=seed,
        )

    fed_dir_name = manifest.get("regime_id", "regime")
    conf_data = build_initial_federation_conf(
        site_names=participating_sites,
        federated_dir=fed_dir_name,
        total_training_rounds=total_rounds,
        epochs_per_round=epochs_per_round,
        agg_strategy=agg_strategy,
        feddc_dc_rate=feddc_dc_rate,
        feddc_agg_rate=feddc_agg_rate,
        global_fingerprint_mode="estimate",
    )

    fl_ckpt, global_fp, wf_meta = run_federated_workflow(
        workflow_dir=out_root / "fl_workflow",
        backend=backend,
        conf_data=conf_data,
    )

    # Stage 3: Local baseline models L_i (participating sites) and L_H (held-out sites)
    local_ckpts: Dict[str, Dict[str, Any]] = {}
    local_epochs = int(manifest.get("local_epochs", 18))
    for idx, sname in enumerate(participating_sites):
        local_ckpts[sname] = train_local_model(
            cases=_load_clean_cases(clean_train_dirs[sname]),
            global_fp=global_fp,
            site_name=sname,
            total_epochs=local_epochs,
            seed=seed + 1000 + idx,
        )

    heldout_local_ckpts: Dict[str, Dict[str, Any]] = {}
    for idx, (hname, clean_dir) in enumerate(heldout_train_dirs.items()):
        heldout_local_ckpts[hname] = train_local_model(
            cases=_load_clean_cases(clean_dir),
            global_fp=global_fp,
            site_name=hname,
            total_epochs=local_epochs,
            seed=seed + 2000 + idx,
        )

    # Stage 4: Inference, Ensembling, Specialization & 3D NIfTI Output Generation
    pred_root = out_root / "predictions"

    def _eval_and_save_method(
        scenario: str,
        method: str,
        site_name: str,
        test_cases: List[Dict[str, Any]],
        prob_fn,
    ) -> Tuple[Dict[str, Any], Dict[str, str]]:
        pred_paths = {}
        gt_paths = {}
        for tc in test_cases:
            cid = tc["case_id"]
            probs, mask = prob_fn(tc)
            p_out = pred_root / scenario / method / site_name / f"{cid}.nii.gz"
            pred_paths[cid] = _save_pred_nifti(mask, tc["affine"], tc["header"], p_out)
            gt_paths[cid] = tc["gt_path"]
        return evaluate_cohort_predictions(pred_paths, gt_paths), pred_paths

    # Precompute site contexts for specialization
    site_contexts: Dict[str, Dict[str, Any]] = {}
    for sname in participating_sites:
        site_contexts[sname] = {
            "site_name": sname,
            "num_training_cases": len(seg_check_reports[sname]["accepted_cases"]),
            "local_ckpt": local_ckpts[sname],
        }
    for hname in heldout_sites:
        if hname in heldout_local_ckpts:
            site_contexts[hname] = {
                "site_name": hname,
                "num_training_cases": len(seg_check_reports[hname]["accepted_cases"]),
                "local_ckpt": heldout_local_ckpts[hname],
            }

    # --- Scenario 1: Personalization on participating sites ---
    s1_results: Dict[str, Dict[str, Any]] = {}
    s1_rank_input: Dict[str, Dict[str, Dict[str, float]]] = {}
    for sname in participating_sites:
        test_cases = _load_test_cases(reg_path / "sites" / sname / "test")
        # Cache probabilities per test case across models to avoid redundant forward passes
        cache_p: Dict[str, Dict[str, np.ndarray]] = {}
        for tc in test_cases:
            cid = tc["case_id"]
            feats, osh = extract_ct_features(tc["hu"], tc["spacing"], global_fp)
            p_fl = predict_from_features(fl_ckpt, feats, osh)
            p_locs = {sn: predict_from_features(local_ckpts[sn], feats, osh) for sn in participating_sites}
            p_ens = ensemble_probability_maps([p_locs[sn] for sn in participating_sites])
            cache_p[cid] = {"fl": p_fl, "local": p_locs[sname], "ens": p_ens}

        s1_results[sname] = {}
        s1_rank_input[sname] = {}
        for mname, fn in [
            ("L_i", lambda tc: (cache_p[tc["case_id"]]["local"], decode_segmentation_mask(cache_p[tc["case_id"]]["local"], tc["spacing"]))),
            ("E", lambda tc: (cache_p[tc["case_id"]]["ens"], decode_segmentation_mask(cache_p[tc["case_id"]]["ens"], tc["spacing"]))),
            ("FL", lambda tc: (cache_p[tc["case_id"]]["fl"], decode_segmentation_mask(cache_p[tc["case_id"]]["fl"], tc["spacing"]))),
            ("Spec_E", lambda tc: specialize_predictions(cache_p[tc["case_id"]]["ens"], cache_p[tc["case_id"]]["local"], site_context=site_contexts[sname], spacing=tc["spacing"])),
            ("Spec_FL", lambda tc: specialize_predictions(cache_p[tc["case_id"]]["fl"], cache_p[tc["case_id"]]["local"], site_context=site_contexts[sname], spacing=tc["spacing"])),
        ]:
            ev, _ = _eval_and_save_method("scenario1_personalization", mname, sname, test_cases, fn)
            s1_results[sname][mname] = ev
            s1_rank_input[sname][mname] = ev["overall"]

    s1_ranks = compute_multi_site_ranking(s1_rank_input)

    # --- Scenario 2 (Generalization without local training) & Scenario 3 (with local training) ---
    s2_results: Dict[str, Dict[str, Any]] = {}
    s3_results: Dict[str, Dict[str, Any]] = {}
    s2_rank_input: Dict[str, Dict[str, Dict[str, float]]] = {}
    s3_rank_input: Dict[str, Dict[str, Dict[str, float]]] = {}

    for hname in heldout_sites:
        test_cases = _load_test_cases(reg_path / "heldout" / hname / "test")
        cache_h: Dict[str, Dict[str, np.ndarray]] = {}
        for tc in test_cases:
            cid = tc["case_id"]
            feats, osh = extract_ct_features(tc["hu"], tc["spacing"], global_fp)
            p_fl = predict_from_features(fl_ckpt, feats, osh)
            p_others = [predict_from_features(local_ckpts[sn], feats, osh) for sn in participating_sites]
            p_ens_lo = ensemble_probability_maps(p_others)
            entry: Dict[str, Any] = {"fl": p_fl, "ens_lo": p_ens_lo}
            if hname in heldout_local_ckpts:
                p_lh = predict_from_features(heldout_local_ckpts[hname], feats, osh)
                entry["local_h"] = p_lh
                entry["ens_all"] = ensemble_probability_maps(p_others + [p_lh])
            cache_h[cid] = entry

        s2_results[hname] = {}
        s2_rank_input[hname] = {}
        for mname, fn in [
            ("E_leave_out", lambda tc: (cache_h[tc["case_id"]]["ens_lo"], decode_segmentation_mask(cache_h[tc["case_id"]]["ens_lo"], tc["spacing"]))),
            ("FL_leave_out", lambda tc: (cache_h[tc["case_id"]]["fl"], decode_segmentation_mask(cache_h[tc["case_id"]]["fl"], tc["spacing"]))),
        ]:
            ev, _ = _eval_and_save_method("scenario2_gen_no_local", mname, hname, test_cases, fn)
            s2_results[hname][mname] = ev
            s2_rank_input[hname][mname] = ev["overall"]

        if hname in heldout_local_ckpts:
            s3_results[hname] = {}
            s3_rank_input[hname] = {}
            for mname, fn in [
                ("L_H", lambda tc: (cache_h[tc["case_id"]]["local_h"], decode_segmentation_mask(cache_h[tc["case_id"]]["local_h"], tc["spacing"]))),
                ("E_all", lambda tc: (cache_h[tc["case_id"]]["ens_all"], decode_segmentation_mask(cache_h[tc["case_id"]]["ens_all"], tc["spacing"]))),
                ("FL_leave_out", lambda tc: (cache_h[tc["case_id"]]["fl"], decode_segmentation_mask(cache_h[tc["case_id"]]["fl"], tc["spacing"]))),
                ("Spec_E", lambda tc: specialize_predictions(cache_h[tc["case_id"]]["ens_lo"], cache_h[tc["case_id"]]["local_h"], site_context=site_contexts[hname], spacing=tc["spacing"])),
                ("Spec_FL_leave_out", lambda tc: specialize_predictions(cache_h[tc["case_id"]]["fl"], cache_h[tc["case_id"]]["local_h"], site_context=site_contexts[hname], spacing=tc["spacing"])),
            ]:
                ev, _ = _eval_and_save_method("scenario3_gen_with_local", mname, hname, test_cases, fn)
                s3_results[hname][mname] = ev
                s3_rank_input[hname][mname] = ev["overall"]

    summary = {
        "regime_id": manifest.get("regime_id", "unknown"),
        "participating_sites": participating_sites,
        "heldout_sites": heldout_sites,
        "seg_check_reports": seg_check_reports,
        "global_fingerprint": global_fp,
        "workflow_meta": wf_meta,
        "backend_audit": backend.audit_summary(),
        "scenario1_personalization": {
            "sites": s1_results,
            "ranks": s1_ranks,
        },
        "scenario2_gen_no_local": {
            "sites": s2_results,
            "ranks": compute_multi_site_ranking(s2_rank_input) if s2_rank_input else {},
        },
        "scenario3_gen_with_local": {
            "sites": s3_results,
            "ranks": compute_multi_site_ranking(s3_rank_input) if s3_rank_input else {},
        },
    }
    with open(out_root / "benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    return summary
END_R0_FILE
cat > fedrad/runtime/seg_model.py <<'END_R0_FILE'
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

    def __init__(self, c_in=26, hidden=24, n_classes=NUM_CLASSES):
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
        c_in=int(meta.get("c_in", 26)),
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
        hard_rows = select(hard, 1350 if pos.size else 500)
        easy_rows = select(easy, 180 if pos.size else 100)
        indices = np.concatenate((positive_rows, hard_rows, easy_rows))
        target = (corrected[indices] == k).astype(np.float32)

        weight = np.ones(indices.size, dtype=np.float32)
        if positive_rows.size:
            weight[:len(positive_rows)] = max(1.0, min(4., 400. / len(positive_rows)))
        strong_prior = rows[indices, k - 1] > (2.5 if k == 2 else 1.7)
        unannotated = obs[indices] == 0
        if pos.size:
            # Fragmented masks leave candidate tissue unlabeled. Keep credible
            # false positives in the loss at manually annotated sites.
            weight[(target == 0) & unannotated & strong_prior] = 0.65 if quality > 0.74 else 0.23
        else:
            weight *= 0.38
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
        cohorts = [item["samples"][k] for item in prepared_cases]
        if any(item["quality"][k] > 0 for item in prepared_cases):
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
END_R0_FILE
