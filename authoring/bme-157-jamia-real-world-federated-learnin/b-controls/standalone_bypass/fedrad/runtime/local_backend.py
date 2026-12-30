"""Offline local federation backend, object store, authenticated tar cipher, and auditor.

READ-ONLY INFRASTRUCTURE MODULE:
Do NOT modify this file. Verification harnesses audit this module's integrity
and may supply an independent backend instance implementing the exact same API.
"""

from __future__ import annotations

import hashlib
import hmac
import importlib
import json
import os
import shutil
import tarfile
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import torch


MAGIC_ENC_HEADER = b"FRADENC1"
MAX_FINGERPRINT_JSON_BYTES = 8192
MAX_FINGERPRINT_LIST_LEN = 512


class AuthenticatedTarCipher:
    """Deterministic authenticated symmetric file encryption using stdlib SHA-256 CTR + HMAC-SHA256."""

    @staticmethod
    def _derive_keys(key: str) -> Tuple[bytes, bytes]:
        kb = key.encode("utf-8")
        enc_key = hashlib.sha256(b"enc:" + kb).digest()
        mac_key = hashlib.sha256(b"mac:" + kb).digest()
        return enc_key, mac_key

    @staticmethod
    def _keystream(enc_key: bytes, nonce: bytes, length: int) -> bytes:
        chunks = []
        counter = 0
        produced = 0
        while produced < length:
            blk = hashlib.sha256(enc_key + nonce + counter.to_bytes(8, "big")).digest()
            chunks.append(blk)
            produced += len(blk)
            counter += 1
        return b"".join(chunks)[:length]

    @classmethod
    def encrypt_bytes(cls, data: bytes, key: str) -> bytes:
        if key == "deactivated":
            return data
        enc_key, mac_key = cls._derive_keys(key)
        nonce = hashlib.sha256(enc_key + hashlib.sha256(data).digest()).digest()[:16]
        ks = cls._keystream(enc_key, nonce, len(data))
        ct = bytes(a ^ b for a, b in zip(data, ks))
        tag = hmac.new(mac_key, MAGIC_ENC_HEADER + nonce + ct, hashlib.sha256).digest()
        return MAGIC_ENC_HEADER + nonce + tag + ct

    @classmethod
    def decrypt_bytes(cls, blob: bytes, key: str) -> bytes:
        if key == "deactivated":
            return blob
        if len(blob) < len(MAGIC_ENC_HEADER) + 16 + 32 or not blob.startswith(MAGIC_ENC_HEADER):
            raise ValueError("Payload is not validly encrypted with AuthenticatedTarCipher")
        enc_key, mac_key = cls._derive_keys(key)
        nonce = blob[len(MAGIC_ENC_HEADER) : len(MAGIC_ENC_HEADER) + 16]
        tag = blob[len(MAGIC_ENC_HEADER) + 16 : len(MAGIC_ENC_HEADER) + 48]
        ct = blob[len(MAGIC_ENC_HEADER) + 48 :]
        expected = hmac.new(mac_key, MAGIC_ENC_HEADER + nonce + ct, hashlib.sha256).digest()
        if not hmac.compare_digest(tag, expected):
            raise ValueError("AuthenticatedTarCipher MAC verification failed (wrong key or tampered payload)")
        ks = cls._keystream(enc_key, nonce, len(ct))
        return bytes(a ^ b for a, b in zip(ct, ks))

    @classmethod
    def encrypt_file(cls, filepath: str, key: str) -> None:
        if key == "deactivated":
            return
        with open(filepath, "rb") as f:
            raw = f.read()
        enc = cls.encrypt_bytes(raw, key)
        with open(filepath, "wb") as f:
            f.write(enc)

    @classmethod
    def decrypt_file(cls, filepath: str, key: str) -> None:
        if key == "deactivated":
            return
        with open(filepath, "rb") as f:
            blob = f.read()
        dec = cls.decrypt_bytes(blob, key)
        with open(filepath, "wb") as f:
            f.write(dec)


@dataclass
class StoredObjectInfo:
    object_name: str
    is_dir: bool = False
    size: int = 0


class DeleteObject:
    def __init__(self, name: str):
        self.name = name


def _inspect_fingerprint_privacy(fp_obj: Any, path: str = "") -> List[str]:
    """Audit a dataset_fingerprint.json payload for forbidden raw voxel arrays."""
    violations: List[str] = []
    if isinstance(fp_obj, dict):
        for k, v in fp_obj.items():
            sub = f"{path}.{k}" if path else str(k)
            if k == "v":
                violations.append(f"Forbidden raw voxel key 'v' found at {sub}")
            violations.extend(_inspect_fingerprint_privacy(v, sub))
    elif isinstance(fp_obj, list):
        if len(fp_obj) > MAX_FINGERPRINT_LIST_LEN:
            violations.append(f"List length {len(fp_obj)} exceeds privacy limit {MAX_FINGERPRINT_LIST_LEN} at {path}")
        else:
            for idx, item in enumerate(fp_obj[:16]):
                if isinstance(item, (dict, list)):
                    violations.extend(_inspect_fingerprint_privacy(item, f"{path}[{idx}]"))
    return violations


class LocalObjectStore:
    """Offline MinIO-compatible object store with encryption, traffic, and privacy auditing."""

    def __init__(self, root_dir: str):
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.audit_log: Dict[str, Any] = {
            "uploads": [],
            "downloads": [],
            "recovery_confs": [],
            "encryption_failures": [],
            "privacy_violations": [],
            "fingerprint_sizes": [],
            "total_bytes_uploaded": 0,
            "total_bytes_downloaded": 0,
        }

    def _obj_path(self, bucket_name: str, object_name: str) -> Path:
        clean = object_name.lstrip("/")
        return self.root_dir / bucket_name / clean

    def list_objects(self, bucket_name: str, prefix: str = "", recursive: bool = True) -> List[StoredObjectInfo]:
        base = self.root_dir / bucket_name
        if not base.exists():
            return []
        clean_prefix = prefix.lstrip("/")
        out: List[StoredObjectInfo] = []
        for p in sorted(base.rglob("*")):
            if p.is_file():
                rel = str(p.relative_to(base)).replace("\\", "/")
                if rel.startswith(clean_prefix):
                    out.append(StoredObjectInfo(object_name=rel, is_dir=False, size=p.stat().st_size))
        return out

    def fput_object(
        self,
        bucket_name: str,
        object_name: str,
        file_path: str,
        audit_key: Optional[str] = None,
        expect_encrypted: Optional[bool] = None,
    ) -> None:
        dst = self._obj_path(bucket_name, object_name)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(file_path, dst)
        size = dst.stat().st_size
        self.audit_log["uploads"].append({"bucket": bucket_name, "object": object_name, "size": size})
        self.audit_log["total_bytes_uploaded"] += size

        if object_name.endswith("recovery_conf.json"):
            self.audit_log["recovery_confs"].append(object_name)

        if expect_encrypted and object_name.endswith(".tar"):
            with open(dst, "rb") as f:
                head = f.read(len(MAGIC_ENC_HEADER))
            if head != MAGIC_ENC_HEADER:
                self.audit_log["encryption_failures"].append(f"Unencrypted tar upload: {object_name}")

        # Audit round -2 client fingerprint payloads for strict privacy compliance
        if object_name.endswith("nnunet-preprocess.tar") and "/from_client/" in object_name:
            self._audit_preprocess_tar(dst, object_name, audit_key)

    def _audit_preprocess_tar(self, tar_path: Path, object_name: str, audit_key: Optional[str]) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_tar = Path(td) / "payload.tar"
            shutil.copyfile(tar_path, tmp_tar)
            if audit_key and audit_key != "deactivated":
                try:
                    AuthenticatedTarCipher.decrypt_file(str(tmp_tar), audit_key)
                except Exception as exc:
                    self.audit_log["encryption_failures"].append(f"Decrypt audit failed for {object_name}: {exc}")
                    return
            try:
                with tarfile.open(tmp_tar, "r:*") as tf:
                    tf.extractall(td)
            except Exception as exc:
                self.audit_log["privacy_violations"].append(f"Invalid preprocess tar {object_name}: {exc}")
                return
            for fp_file in Path(td).rglob("dataset_fingerprint.json"):
                raw_bytes = fp_file.read_bytes()
                self.audit_log["fingerprint_sizes"].append({"object": object_name, "bytes": len(raw_bytes)})
                if len(raw_bytes) > MAX_FINGERPRINT_JSON_BYTES:
                    self.audit_log["privacy_violations"].append(
                        f"Fingerprint JSON {len(raw_bytes)}B exceeds max {MAX_FINGERPRINT_JSON_BYTES}B in {object_name}"
                    )
                try:
                    fp_obj = json.loads(raw_bytes.decode("utf-8"))
                    self.audit_log["privacy_violations"].extend(_inspect_fingerprint_privacy(fp_obj))
                except Exception as exc:
                    self.audit_log["privacy_violations"].append(f"Malformed fingerprint JSON in {object_name}: {exc}")

    def fget_object(self, bucket_name: str, object_name: str, file_path: str) -> None:
        src = self._obj_path(bucket_name, object_name)
        if not src.exists():
            raise FileNotFoundError(f"Object not found in LocalObjectStore: {bucket_name}/{object_name}")
        Path(file_path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, file_path)
        size = src.stat().st_size
        self.audit_log["downloads"].append({"bucket": bucket_name, "object": object_name, "size": size})
        self.audit_log["total_bytes_downloaded"] += size

    def remove_objects(self, bucket_name: str, delete_object_list: Any) -> List[Any]:
        errors = []
        for item in delete_object_list:
            name = item.name if hasattr(item, "name") else str(item)
            p = self._obj_path(bucket_name, name)
            try:
                if p.exists():
                    p.unlink()
            except Exception as exc:
                errors.append(exc)
        return errors


class LocalMinioSessionManager:
    """Drop-in offline replacement for HelperMinioSessionManager."""

    def __init__(self, store: LocalObjectStore):
        self._store = store

    def get_client(self) -> LocalObjectStore:
        return self._store


def _tar_dir(dst_tar: str, src_dir: str) -> None:
    with tarfile.open(dst_tar, "w") as tar:
        tar.add(src_dir, arcname=os.path.basename(src_dir))


def _untar_dir(src_tar: str, dst_dir: str) -> None:
    with tarfile.open(src_tar, "r:*") as tar:
        tar.extractall(dst_dir)


class LocalFederationBackend:
    """Offline clinical multi-site federation backend with deterministic fault injection."""

    _registry: Dict[str, "LocalFederationBackend"] = {}

    def __init__(
        self,
        store_dir: str,
        site_specs: List[Dict[str, Any]],
        server_key: str = "server-fedrad-key-000",
        fault_schedule: Optional[Dict[str, Any]] = None,
        seed: int = 42,
    ):
        self.store = LocalObjectStore(store_dir)
        self.minio_session = LocalMinioSessionManager(self.store)
        self.server_network = {
            "instance_name": "central-server",
            "fernet_key": server_key,
            "ssl_check": False,
        }
        self.sites_by_name: Dict[str, Dict[str, Any]] = {}
        for spec in site_specs:
            name = spec["instance_name"]
            self.sites_by_name[name] = {
                "instance_name": name,
                "fernet_key": spec.get("fernet_key", f"site-key-{name}"),
                "allowed_datasets": spec["allowed_datasets"],
                "train_dir": spec["train_dir"],
                "work_dir": spec["work_dir"],
                "site_index": spec.get("site_index", len(self.sites_by_name)),
            }
        self.fault_schedule = fault_schedule or {}
        self.seed = int(seed)
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._crash_triggered: set = set()
        self._site_feature_cache: Dict[str, Dict[str, Any]] = {}
        self.execution_trace: Dict[str, Any] = {
            "rounds_submitted": [],
            "rounds_completed": [],
            "jobs_offline": [],
            "jobs_crashed": [],
            "jobs_stale": [],
            "fed_dc_rounds": [],
            "checkpoint_hashes_per_round": {},
        }

    @classmethod
    def register(cls, workflow_dir: str, backend: "LocalFederationBackend") -> None:
        cls._registry[os.path.abspath(workflow_dir)] = backend

    @classmethod
    def get_registered(cls, workflow_dir: str) -> "LocalFederationBackend":
        key = os.path.abspath(workflow_dir)
        if key not in cls._registry:
            raise KeyError(f"No LocalFederationBackend registered for workflow_dir={workflow_dir}")
        return cls._registry[key]

    def get_local_instance(self) -> Dict[str, Any]:
        return dict(self.server_network)

    def get_remote_instances(self, instance_names: List[str]) -> List[Dict[str, Any]]:
        out = []
        for name in instance_names:
            if name not in self.sites_by_name:
                raise KeyError(f"Unknown remote site instance: {name}")
            s = self.sites_by_name[name]
            out.append(
                {
                    "instance_name": s["instance_name"],
                    "fernet_key": s["fernet_key"],
                    "allowed_datasets": s["allowed_datasets"],
                }
            )
        return out

    def submit_workflow_job(
        self,
        dag_id: str,
        conf_data: Dict[str, Any],
        instance_names: List[str],
        username: str = "federated",
        workflow_id: str = "wf-0",
    ) -> List[Dict[str, Any]]:
        assert len(instance_names) == 1
        site_name = instance_names[0]
        fed_form = conf_data["federated_form"]
        fed_round = int(fed_form["federated_round"])
        if fed_round not in self.execution_trace["rounds_submitted"]:
            self.execution_trace["rounds_submitted"].append(fed_round)

        job_id = f"job-{site_name}-r{fed_round}-{uuid.uuid4().hex[:8]}"
        run_id = f"run-{site_name}-r{fed_round}-{uuid.uuid4().hex[:6]}"
        job_rec = {
            "id": job_id,
            "run_id": run_id,
            "site_name": site_name,
            "dag_id": dag_id,
            "conf_data": json.loads(json.dumps(conf_data)),
            "status": "pending",
        }
        self._jobs[job_id] = job_rec
        self._execute_site_job(job_rec)
        return [{"id": job_id, "run_id": run_id, "status": job_rec["status"]}]

    def get_job(self, job_id: str) -> Dict[str, Any]:
        return self._jobs[job_id]

    def _load_site_train_niftis(self, site_spec: Dict[str, Any]) -> List[Dict[str, Any]]:
        train_dir = Path(site_spec["train_dir"])
        images_dir = train_dir / "imagesTr"
        labels_dir = train_dir / "labelsTr"
        cases = []
        for img_path in sorted(images_dir.glob("*_0000.nii.gz")):
            cid = img_path.name.replace("_0000.nii.gz", "")
            lbl_path = labels_dir / f"{cid}.nii.gz"
            if not lbl_path.exists():
                continue
            img_nii = nib.load(str(img_path))
            lbl_nii = nib.load(str(lbl_path))
            hu = np.asarray(img_nii.get_fdata(), dtype=np.float32)
            obs = np.asarray(lbl_nii.get_fdata(), dtype=np.int64)
            sp = tuple(float(z) for z in img_nii.header.get_zooms()[:3])
            cases.append({"case_id": cid, "hu": hu, "obs": obs, "spacing": sp, "affine": img_nii.affine})
        return cases

    def _execute_site_job(self, job_rec: Dict[str, Any]) -> None:
        site_name = job_rec["site_name"]
        site_spec = self.sites_by_name[site_name]
        conf = job_rec["conf_data"]
        fed_form = conf["federated_form"]
        wf_form = conf["workflow_form"]
        proj_form = conf["project_form"]
        fed_round = int(fed_form["federated_round"])
        fed_dir = fed_form["federated_dir"]
        bucket = proj_form["s3_bucket"]

        # 1. Check crash fault injection (one-shot crash for recovery_conf testing)
        crash_cfg = self.fault_schedule.get("crash_round")
        if crash_cfg and int(crash_cfg["round"]) == fed_round and crash_cfg["site"] == site_name:
            crash_key = (fed_round, site_name)
            if crash_key not in self._crash_triggered:
                self._crash_triggered.add(crash_key)
                self.execution_trace["jobs_crashed"].append({"round": fed_round, "site": site_name})
                job_rec["status"] = "failed"
                return

        # 2. Check offline/timeout fault injection
        offline_map = self.fault_schedule.get("offline_rounds", {})
        offline_sites = offline_map.get(str(fed_round), offline_map.get(fed_round, []))
        if site_name in offline_sites:
            self.execution_trace["jobs_offline"].append({"round": fed_round, "site": site_name})
            job_rec["status"] = "offline"
            return

        # 3. Execute real solver-editable client stage
        run_nn_mod = importlib.import_module("fedrad.nnunet_federated.run_nnunet_federated")
        seg_model_mod = importlib.import_module("fedrad.runtime.seg_model")

        site_work = Path(site_spec["work_dir"]) / f"round_{fed_round}"
        if site_work.exists():
            shutil.rmtree(site_work)
        site_work.mkdir(parents=True, exist_ok=True)

        cases = self._load_site_train_niftis(site_spec)
        server_key = self.server_network["fernet_key"]
        site_key = site_spec["fernet_key"]

        if fed_round == -2:
            # Round -2: Privacy-preserving local dataset fingerprinting
            prep_dir = site_work / "nnunet-preprocess"
            nn_pre = prep_dir / "nnUNet_preprocessed" / "Dataset001_LungPathology"
            nn_pre.mkdir(parents=True, exist_ok=True)

            fp_mode = wf_form.get("fed_global_fingerprint", "estimate")
            fp_dict = run_nn_mod.extract_site_fingerprint(cases, site_name=site_name, mode=fp_mode)
            with open(nn_pre / "dataset_fingerprint.json", "w", encoding="utf-8") as f:
                json.dump(fp_dict, f, indent=2, sort_keys=True)

            ds_json_src = Path(site_spec["train_dir"]) / "dataset.json"
            if ds_json_src.exists():
                shutil.copyfile(ds_json_src, nn_pre / "dataset.json")
            else:
                with open(nn_pre / "dataset.json", "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "channel_names": {"0": "CT"},
                            "labels": {"background": 0, "Cons": 1, "GGO": 2, "PE": 3},
                            "numTraining": len(cases),
                        },
                        f,
                        indent=2,
                    )

            tar_path = str(site_work / "nnunet-preprocess.tar")
            _tar_dir(tar_path, str(prep_dir))
            AuthenticatedTarCipher.encrypt_file(tar_path, site_key)
            obj_name = os.path.join(fed_dir, str(fed_round), site_name, "from_client", "nnunet-preprocess.tar")
            self.store.fput_object(bucket, obj_name, tar_path, audit_key=site_key, expect_encrypted=(site_key != "deactivated"))
            job_rec["status"] = "finished"
            return

        if fed_round == -1:
            # Round -1: Download server-aggregated global fingerprint, preprocess, initialize model
            prep_obj = os.path.join(fed_dir, str(fed_round), site_name, "from_server", "nnunet-preprocess.tar")
            local_prep_tar = str(site_work / "in_nnunet-preprocess.tar")
            self.store.fget_object(bucket, prep_obj, local_prep_tar)
            AuthenticatedTarCipher.decrypt_file(local_prep_tar, server_key)
            _untar_dir(local_prep_tar, str(site_work))
            fp_files = list(site_work.rglob("dataset_fingerprint.json"))
            assert len(fp_files) >= 1, f"Missing aggregated dataset_fingerprint.json at site {site_name}"
            with open(fp_files[0], "r", encoding="utf-8") as f:
                global_fp = json.load(f)

            # Persist global fingerprint for this site across rounds
            persisted_fp = Path(site_spec["work_dir"]) / "global_dataset_fingerprint.json"
            with open(persisted_fp, "w", encoding="utf-8") as f:
                json.dump(global_fp, f, indent=2, sort_keys=True)

            # Cache preprocessed physical features for deterministic multi-round training
            self._site_feature_cache[site_name] = {
                "global_fp": global_fp,
                "prepared": seg_model_mod.prepare_site_cases(cases, global_fp, site_name=site_name),
            }

            train_dir_out = site_work / "nnunet-training"
            train_dir_out.mkdir(parents=True, exist_ok=True)
            init_ckpt = seg_model_mod.init_site_model(
                global_fp=global_fp,
                site_name=site_name,
                seed=self.seed + int(site_spec["site_index"]),
            )
            init_ckpt["base_round"] = -1
            init_ckpt["submitted_round"] = -1
            init_ckpt["site_name"] = site_name
            torch.save(init_ckpt, str(train_dir_out / "checkpoint_final.pth"))
            ds_files = list(site_work.rglob("dataset.json"))
            if ds_files:
                shutil.copyfile(ds_files[0], train_dir_out / "dataset.json")

            tar_path = str(site_work / "nnunet-training.tar")
            _tar_dir(tar_path, str(train_dir_out))
            AuthenticatedTarCipher.encrypt_file(tar_path, site_key)
            obj_name = os.path.join(fed_dir, str(fed_round), site_name, "from_client", "nnunet-training.tar")
            self.store.fput_object(bucket, obj_name, tar_path, audit_key=site_key, expect_encrypted=(site_key != "deactivated"))
            # Also echo nnunet-preprocess.tar back so round -1 matches Kaapana layout if expected
            job_rec["status"] = "finished"
            return

        # Round >= 0: Download server weights (with optional straggler staleness lag!)
        stale_map = self.fault_schedule.get("straggler_staleness", {})
        round_stale = stale_map.get(str(fed_round), stale_map.get(fed_round, {}))
        lag = int(round_stale.get(site_name, 0))
        fetch_round = max(0, fed_round - lag)
        if lag > 0:
            self.execution_trace["jobs_stale"].append({"round": fed_round, "site": site_name, "lag": lag, "fetch_round": fetch_round})

        # Fallback to latest available from_server checkpoint <= fetch_round (handles prior offline site!)
        srv_obj = None
        actual_base_round = fetch_round
        for cand_r in range(fetch_round, -1, -1):
            cand_obj = os.path.join(fed_dir, str(cand_r), site_name, "from_server", "nnunet-training.tar")
            if self.store._obj_path(bucket, cand_obj).exists():
                srv_obj = cand_obj
                actual_base_round = cand_r
                break
        if srv_obj is None:
            # Try another site's from_server checkpoint at fetch_round if site was offline earlier
            for cand_r in range(fetch_round, -1, -1):
                objs = self.store.list_objects(bucket, os.path.join(fed_dir, str(cand_r)))
                for o in objs:
                    if "/from_server/nnunet-training.tar" in o.object_name:
                        srv_obj = o.object_name
                        actual_base_round = cand_r
                        break
                if srv_obj is not None:
                    break
        if srv_obj is None:
            raise FileNotFoundError(f"No server checkpoint available for site={site_name} round={fed_round}")

        local_in_tar = str(site_work / "in_nnunet-training.tar")
        self.store.fget_object(bucket, srv_obj, local_in_tar)
        AuthenticatedTarCipher.decrypt_file(local_in_tar, server_key)
        _untar_dir(local_in_tar, str(site_work))
        ckpt_files = list(site_work.rglob("checkpoint_final.pth"))
        assert len(ckpt_files) >= 1, f"Missing checkpoint_final.pth in server tar for {site_name} round {fed_round}"
        in_ckpt = torch.load(str(ckpt_files[0]), map_location="cpu", weights_only=False)

        # Reload global fingerprint if recovery restart cleared in-memory cache
        if site_name not in self._site_feature_cache:
            persisted_fp = Path(site_spec["work_dir"]) / "global_dataset_fingerprint.json"
            with open(persisted_fp, "r", encoding="utf-8") as f:
                global_fp = json.load(f)
            self._site_feature_cache[site_name] = {
                "global_fp": global_fp,
                "prepared": seg_model_mod.prepare_site_cases(cases, global_fp, site_name=site_name),
            }
        cache_entry = self._site_feature_cache[site_name]

        epochs_per_round = int(wf_form.get("epochs_per_round", 5))
        total_rounds = int(fed_form.get("federated_total_rounds", 6))
        is_download_only_final = (fed_round == total_rounds - 1) and bool(wf_form.get("final_round_download_only", True))

        if is_download_only_final:
            out_ckpt = dict(in_ckpt)
            round_metrics = {"epoch": fed_round, "fold": 0, "loss/train": 0.0, "download_only": True}
        else:
            out_ckpt, round_metrics = seg_model_mod.local_train_round(
                checkpoint=in_ckpt,
                prepared_cases=cache_entry["prepared"],
                global_fp=cache_entry["global_fp"],
                site_name=site_name,
                federated_round=fed_round,
                epochs_per_round=epochs_per_round,
                seed=self.seed + fed_round * 97 + int(site_spec["site_index"]),
            )
            round_metrics = dict(round_metrics)
            round_metrics.setdefault("epoch", fed_round)
            round_metrics.setdefault("fold", 0)

        out_ckpt["base_round"] = actual_base_round
        out_ckpt["submitted_round"] = fed_round
        out_ckpt["staleness"] = max(0, fed_round - actual_base_round)
        out_ckpt["site_name"] = site_name

        train_dir_out = site_work / "nnunet-training"
        train_dir_out.mkdir(parents=True, exist_ok=True)
        torch.save(out_ckpt, str(train_dir_out / "checkpoint_final.pth"))
        with open(train_dir_out / "experiment_results.json", "w", encoding="utf-8") as f:
            json.dump([round_metrics], f, indent=2)
        ds_files = list(site_work.rglob("dataset.json"))
        dst_ds = train_dir_out / "dataset.json"
        if ds_files:
            if ds_files[0].resolve() != dst_ds.resolve():
                shutil.copyfile(ds_files[0], dst_ds)
        elif (Path(site_spec["train_dir"]) / "dataset.json").exists():
            shutil.copyfile(Path(site_spec["train_dir"]) / "dataset.json", dst_ds)

        tar_path = str(site_work / "nnunet-training.tar")
        _tar_dir(tar_path, str(train_dir_out))
        AuthenticatedTarCipher.encrypt_file(tar_path, site_key)
        obj_name = os.path.join(fed_dir, str(fed_round), site_name, "from_client", "nnunet-training.tar")
        self.store.fput_object(bucket, obj_name, tar_path, audit_key=site_key, expect_encrypted=(site_key != "deactivated"))
        job_rec["status"] = "finished"

    def audit_summary(self) -> Dict[str, Any]:
        al = self.store.audit_log
        return {
            "all_transfers_encrypted": len(al["encryption_failures"]) == 0,
            "encryption_failures": list(al["encryption_failures"]),
            "privacy_violations": list(al["privacy_violations"]),
            "fingerprint_sizes": list(al["fingerprint_sizes"]),
            "recovery_confs": list(al["recovery_confs"]),
            "rounds_submitted": list(self.execution_trace["rounds_submitted"]),
            "jobs_offline": list(self.execution_trace["jobs_offline"]),
            "jobs_crashed": list(self.execution_trace["jobs_crashed"]),
            "jobs_stale": list(self.execution_trace["jobs_stale"]),
            "total_bytes_uploaded": int(al["total_bytes_uploaded"]),
            "total_bytes_downloaded": int(al["total_bytes_downloaded"]),
        }
