"""Core federated training orchestration base class (offline local-backend edition)."""

import collections
import functools
import json
import os
import random
import shutil
import tarfile
import time
import uuid
from abc import ABC, abstractmethod

import numpy as np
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
                "args": [str(a) for a in args],
                "kwargs": {k: str(v) for k, v in kwargs.items()},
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
            tar.extractall(dst_dir)

    @staticmethod
    def apply_tar_action(dst_filename, src_dir):
        with tarfile.open(dst_filename, "w:gz" if dst_filename.endswith("gz") else "w") as tar:
            tar.add(src_dir, arcname=os.path.basename(src_dir))

    def get_conf(self, workflow_dir=None):
        conf_path = os.path.join(workflow_dir, "conf", "conf.json")
        with open(conf_path, "r", encoding="utf-8") as f:
            conf_data = json.load(f)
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
        self.run_in_parallel = False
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
        self.minioSession = self.backend.minio_session

        self.aggregation_strategy = "fedavg"
        if "aggregation_strategy" in self.remote_conf_data.get("federated_form", {}):
            agg_cfg = self.remote_conf_data["federated_form"]["aggregation_strategy"]
            self.aggregation_strategy = agg_cfg["agg_strategy_method"]
            if self.aggregation_strategy == "feddc":
                self.agg_rate = int(agg_cfg["feddc_aggregation_rate"])
                self.dc_rate = int(agg_cfg["feddc_daisychaining_rate"])

    @timeit
    def distribute_jobs(self, federated_round):
        self.remote_conf_data["federated_form"]["federated_round"] = federated_round

        for site_info in self.remote_sites:
            sname = site_info["instance_name"]
            if sname not in self.tmp_federated_site_info:
                self.tmp_federated_site_info[sname] = {}
                self.remote_conf_data["federated_form"]["from_previous_dag_run"] = None
                self.remote_conf_data["federated_form"]["before_previous_dag_run"] = None
            else:
                self.remote_conf_data["federated_form"]["before_previous_dag_run"] = self.tmp_federated_site_info[
                    sname
                ].get("before_previous_dag_run")
                self.remote_conf_data["federated_form"]["from_previous_dag_run"] = self.tmp_federated_site_info[
                    sname
                ].get("from_previous_dag_run")

            response = self.backend.submit_workflow_job(
                dag_id=self.remote_conf_data["federated_form"]["remote_dag_id"],
                conf_data=self.remote_conf_data,
                username=self.local_conf_data["workflow_form"].get("username", "federated"),
                instance_names=[sname],
                workflow_id=self.local_conf_data["workflow_form"].get("workflow_id", "wf-0"),
            )
            self.tmp_federated_site_info[sname] = {
                "job_id": response[0]["id"],
                "fernet_key": site_info["fernet_key"],
            }

    @timeit
    def wait_for_jobs(self, federated_round):
        updated = {instance_name: False for instance_name in self.tmp_federated_site_info}
        for instance_name, tmp_site_info in self.tmp_federated_site_info.items():
            job = self.backend.get_job(tmp_site_info["job_id"])
            if job["status"] == "finished":
                updated[instance_name] = True
                tmp_site_info["before_previous_dag_run"] = job["conf_data"]["federated_form"]["from_previous_dag_run"]
                tmp_site_info["from_previous_dag_run"] = job["run_id"]
            elif job["status"] == "failed":
                raise ValueError(
                    "A client job failed, interrupting; use recovery_conf to continue training."
                )
        if bool(np.sum(list(updated.values())) == len(self.remote_sites)) is False:
            raise ValueError("There are lacking updates from offline/straggling sites!")

    @timeit
    def download_minio_objects_to_workflow_dir(self, federated_round, tmp_central_site_info):
        project_bucket = self.remote_conf_data["project_form"]["s3_bucket"]
        if federated_round > 0:
            previous_federated_round_dir = os.path.join(
                self.remote_conf_data["federated_form"]["federated_dir"],
                str(federated_round - 1),
            )
        else:
            previous_federated_round_dir = None
        current_federated_round_dir = os.path.join(
            self.remote_conf_data["federated_form"]["federated_dir"],
            str(federated_round),
        )
        next_federated_round_dir = os.path.join(
            self.remote_conf_data["federated_form"]["federated_dir"],
            str(federated_round + 1),
        )

        for instance_name, tmp_site_info in tmp_central_site_info.items():
            tmp_site_info["file_paths"] = []
            tmp_site_info["next_object_names"] = []

            minio_client = self.minioSession.get_client()
            objects = minio_client.list_objects(
                project_bucket,
                os.path.join(current_federated_round_dir, instance_name),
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
                tmp_site_info["file_paths"].append(file_path)
                tmp_site_info["next_object_names"].append(
                    obj.object_name.replace(current_federated_round_dir, next_federated_round_dir)
                )

            if previous_federated_round_dir is not None:
                minio_rmtree(
                    minio_client,
                    project_bucket,
                    os.path.join(previous_federated_round_dir, instance_name),
                )

    @abstractmethod
    @timeit
    def update_data(self, federated_round, tmp_central_site_info):
        pass

    def load_model_weights(self, current_federated_round_dir=None):
        """Load site checkpoints and return an OrderedDict mapping site_name -> network_weights."""
        site_model_weights_dict = collections.OrderedDict()
        for fname in sorted(current_federated_round_dir.rglob("checkpoint_final.pth")):
            checkpoint = torch.load(fname, map_location=torch.device("cpu"), weights_only=False)
            modified_fname = str(fname).replace(str(current_federated_round_dir), "")
            site_name = modified_fname.split("/")[1]
            site_model_weights_dict[site_name] = checkpoint["network_weights"]
        return site_model_weights_dict

    def fed_avg(self, site_model_weights_dict=None):
        """Standard sample-count-weighted federated averaging."""
        num_samples_per_client = {}
        client_instance_names = []

        dataset_limit = self.remote_conf_data.get("data_form", {}).get("dataset_limit", None)
        for site_idx, _ in enumerate(self.remote_sites):
            sname = self.remote_sites[site_idx]["instance_name"]
            client_instance_names.append(sname)
            dataset_name = self.remote_conf_data["data_form"]["dataset_name"]
            allowed_datasets = self.remote_sites[site_idx]["allowed_datasets"]
            identifiers = next(
                (dataset["identifiers"] for dataset in allowed_datasets if dataset["name"] == dataset_name),
                [],
            )
            num_identifiers_in_dataset = len(identifiers)
            num_samples_per_client[sname] = (
                num_identifiers_in_dataset
                if dataset_limit is None
                else min(num_identifiers_in_dataset, dataset_limit)
            )
        num_all_samples = sum(num_samples_per_client.values())

        network_weights = site_model_weights_dict[client_instance_names[0]]
        keys = list(network_weights.keys())
        address_key_dict = {}
        for k in keys:
            address = network_weights[k].data_ptr()
            if address not in address_key_dict:
                address_key_dict[address] = [k]
            else:
                address_key_dict[address].append(k)

        for a in address_key_dict:
            for client_instance_name, net in site_model_weights_dict.items():
                if client_instance_name == client_instance_names[0]:
                    network_weights[address_key_dict[a][0]] = (
                        network_weights[address_key_dict[a][0]] * num_samples_per_client[client_instance_name]
                    )
                else:
                    network_weights[address_key_dict[a][0]] += (
                        net[address_key_dict[a][0]] * num_samples_per_client[client_instance_name]
                    )
            network_weights[address_key_dict[a][0]] /= num_all_samples

        return_model_weights_dict = collections.OrderedDict()
        for site in site_model_weights_dict:
            return_model_weights_dict[site] = network_weights
        return return_model_weights_dict

    def fed_dc(self, site_model_weights_dict=None, federated_round=None):
        """Federated daisy-chaining with periodic aggregation."""
        if (federated_round % self.dc_rate) == (self.dc_rate - 1):
            site_keys = list(site_model_weights_dict.keys())
            shuffled_site_keys = random.sample(site_keys, len(site_keys))
            return_model_weights_dict = dict(
                zip(
                    shuffled_site_keys,
                    [site_model_weights_dict[key] for key in shuffled_site_keys],
                )
            )
        if (federated_round % self.agg_rate) == (self.agg_rate - 1):
            return_model_weights_dict = self.fed_avg(site_model_weights_dict)
        if ((federated_round % self.agg_rate) != (self.agg_rate - 1)) and (
            (federated_round % self.dc_rate) != (self.dc_rate - 1)
        ):
            raise ValueError("Error while FedDC: Neither Daisy Chaining nor Aggregation was computed!")
        return return_model_weights_dict

    def _save_model_weights(self, fname=None, model_weights=None):
        checkpoint = torch.load(str(fname), map_location=torch.device("cpu"), weights_only=False)
        os.remove(fname)
        checkpoint["network_weights"] = model_weights
        torch.save(checkpoint, str(fname))

    def save_model_weights(self, current_federated_round_dir=None, processed_site_model_weights_dict=None):
        last_fname = None
        for fname in sorted(current_federated_round_dir.rglob("checkpoint_final.pth")):
            modified_fname = str(fname).replace(str(current_federated_round_dir), "")
            site_name = modified_fname.split("/")[1]
            self._save_model_weights(str(fname), processed_site_model_weights_dict[site_name])
            last_fname = str(fname)
        return last_fname

    @timeit
    def upload_workflow_dir_to_minio_object(self, federated_round, tmp_central_site_info):
        for instance_name, tmp_site_info in tmp_central_site_info.items():
            for file_path, next_object_name in zip(tmp_site_info["file_paths"], tmp_site_info["next_object_names"]):
                file_path = file_path.replace("/from_client", "").replace("/from_server", "")
                file_dir = file_path.replace(".tar", "")
                KaapanaFederatedTrainingBase.apply_tar_action(file_path, file_dir)
                KaapanaFederatedTrainingBase.fernet_encryptfile(file_path, self.client_network["fernet_key"])
                next_object_name = next_object_name.replace("from_client", "from_server")
                minio_client = self.minioSession.get_client()
                minio_client.fput_object(
                    self.remote_conf_data["project_form"]["s3_bucket"],
                    next_object_name,
                    file_path,
                    audit_key=self.client_network["fernet_key"],
                    expect_encrypted=(self.client_network["fernet_key"] != "deactivated"),
                )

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
        if self.run_in_parallel is False:
            self.distribute_jobs(federated_round=federated_round)

        self.wait_for_jobs(federated_round=federated_round)
        tmp_central_site_info = {
            instance_name: tmp_site_info for instance_name, tmp_site_info in self.tmp_federated_site_info.items()
        }
        self.on_wait_for_jobs_end(federated_round=federated_round)
        self.create_recovery_conf(federated_round=federated_round)
        if (
            self.run_in_parallel is True
            and (federated_round + 1) < self.remote_conf_data["federated_form"]["federated_total_rounds"]
        ):
            self.distribute_jobs(federated_round=federated_round + 1)

        self.central_steps(federated_round=federated_round, tmp_central_site_info=tmp_central_site_info)

    def create_recovery_conf(self, federated_round):
        self.tmp_federated_site_info = {
            instance_name: {
                k: tmp_site_info.get(k) for k in ["from_previous_dag_run", "before_previous_dag_run"]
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
        with open(recovery_path, "w", encoding="utf-8") as jsonData:
            json.dump(recovery_conf, jsonData, indent=2, sort_keys=True, ensure_ascii=True)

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
