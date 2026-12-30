"""Isolated candidate worker (runs under `python3 -I` with /workspace first on sys.path)."""
import argparse
import inspect
import io
import pickle
import resource
import sys
import time
import traceback

import numpy as np

MAX_NPY_BYTES = 1_048_576


def npy_total_bytes(out_dict):
    total = 0
    for key in ("mass", "bonds", "poses", "labels"):
        buf = io.BytesIO()
        np.save(buf, np.asarray(out_dict[key]), allow_pickle=False)
        total += buf.tell()
    return total


def run_dispatch_probe(out_path: str):
    sys.path.insert(0, "/workspace")
    res = {"ok": False, "error": None, "checks": {}}
    try:
        from core.models.bridge import BFNBase
        from core.models.common import GaussianSmearing as OrigGaussianSmearing
        import core.models.model as model_mod
        from core.models.model import ScoreModel

        res["checks"]["is_bfn_subclass"] = bool(issubclass(ScoreModel, BFNBase))
        res["checks"]["original_gaussian_smearing"] = bool(
            getattr(model_mod, "GaussianSmearing", None) is OrigGaussianSmearing
        )
        sig_im = list(inspect.signature(ScoreModel.interdependency_modeling).parameters.keys())
        sig_sp = list(inspect.signature(ScoreModel.sample).parameters.keys())
        res["checks"]["sig_interdependency_modeling"] = (sig_im == ["self", "case"])
        res["checks"]["sig_sample"] = (sig_sp == ["self", "case", "contacts", "mass", "bonds"])

        rng = np.random.default_rng(424242)
        max_contact_diff = 0.0
        order_ok = True
        forward_ok = True
        return_ok = True

        for probe_idx, (H, L, N, P, drifted) in enumerate(
            [(1, 4, 2, 2, False), (3, 12, 5, 7, False), (5, 25, 8, 15, True)]
        ):
            xyz = rng.uniform(-15.0, 15.0, size=(H, L, 3)).astype(np.float64)
            pocket = rng.uniform(-15.0, 15.0, size=(P, 3)).astype(np.float64)
            hist = np.repeat(xyz[:, None, :, :], 3, axis=1)
            if drifted:
                load = rng.uniform(-1.0, 1.0, size=(N, 9)).astype(np.float64)
                standard = rng.normal(size=(N, 8, 16)).astype(np.float64)
                noise = np.full((N, 8, 16), 0.2, dtype=np.float64)
            else:
                load = np.empty((N, 0), dtype=np.float64)
                standard = np.empty((N, 0, 16), dtype=np.float64)
                noise = np.empty((N, 0, 16), dtype=np.float64)
            case = dict(
                xyz=xyz,
                history=hist,
                kinds=np.arange(L, dtype=np.int64) % 13,
                graph=np.zeros((L, L), dtype=np.int64),
                pocket=pocket,
                prior=np.full(H, 1.0 / H, dtype=np.float64),
                dwell=np.full(4, 0.25, dtype=np.float64),
                time=np.array(0.15, dtype=np.float64),
                scale=np.array(2.0, dtype=np.float64),
                obs=np.zeros((N, 3), dtype=np.float64),
                simplex=np.full((N, 13), 1.0 / 13.0, dtype=np.float64),
                restraint=np.ones(N - 1, dtype=np.float64),
                sd=np.ones(N - 1, dtype=np.float64),
                readout=np.zeros(N, dtype=np.int64),
                load=load, standard=standard, noise=noise,
            )
            sent_mass = rng.uniform(0.0, 1.0, size=(H, N, N)).astype(np.float64)
            sent_bonds = rng.uniform(0.0, 1.0, size=(N, N)).astype(np.float64)
            sent_poses = np.zeros((8,), dtype=np.int64)
            sent_labels = np.tile(np.arange(N, dtype=np.int64), (8, 1))
            calls = []
            captured = {}

            class SpyScoreModel(ScoreModel):
                def interdependency_modeling(self, c):
                    calls.append("interdependency_modeling")
                    return sent_mass, sent_bonds

                def sample(self, c, contacts, mass, bonds):
                    calls.append("sample")
                    captured["contacts"] = np.array(contacts, copy=True)
                    captured["mass"] = np.array(mass, copy=True)
                    captured["bonds"] = np.array(bonds, copy=True)
                    return sent_poses, sent_labels

            spy = SpyScoreModel()
            out = spy.reconstruct(case)
            if calls != ["interdependency_modeling", "sample"]:
                order_ok = False
            diff_ref = np.linalg.norm(xyz[:, :, None, :] - pocket[None, None, :, :], axis=-1)
            ref_contacts = np.exp(-0.5 * (diff_ref - 3.5) ** 2)
            if captured.get("contacts") is None or captured["contacts"].shape != ref_contacts.shape:
                max_contact_diff = float("inf")
            else:
                d = float(np.max(np.abs(captured["contacts"] - ref_contacts)))
                max_contact_diff = max(max_contact_diff, d)
            if not (np.array_equal(captured["mass"], sent_mass) and np.array_equal(captured["bonds"], sent_bonds)):
                forward_ok = False
            if not (
                isinstance(out, dict)
                and np.array_equal(np.asarray(out["mass"]), sent_mass)
                and np.array_equal(np.asarray(out["bonds"]), sent_bonds)
                and np.array_equal(np.asarray(out["poses"]), sent_poses)
                and np.array_equal(np.asarray(out["labels"]), sent_labels)
            ):
                return_ok = False

        res["checks"]["dispatch_order"] = order_ok
        res["checks"]["contact_propagation_ok"] = bool(max_contact_diff < 1e-11)
        res["checks"]["max_contact_diff"] = max_contact_diff
        res["checks"]["forward_mass_bonds"] = forward_ok
        res["checks"]["return_passthrough"] = return_ok
        res["ok"] = all(
            bool(res["checks"][k])
            for k in (
                "is_bfn_subclass",
                "original_gaussian_smearing",
                "sig_interdependency_modeling",
                "sig_sample",
                "dispatch_order",
                "contact_propagation_ok",
                "forward_mass_bonds",
                "return_passthrough",
            )
        )
    except Exception:
        res["error"] = traceback.format_exc()
    with open(out_path, "wb") as f:
        pickle.dump(res, f, protocol=pickle.HIGHEST_PROTOCOL)


def run_cases(in_path: str, out_path: str):
    t_start = time.perf_counter()
    sys.path.insert(0, "/workspace")
    payload = {"ok": False, "error": None, "outputs": [], "wall_sec": 0.0, "peak_rss_mib": 0.0}
    try:
        from core.models.model import ScoreModel

        with open(in_path, "rb") as f:
            cases = pickle.load(f)

        model = ScoreModel()
        outputs = []
        max_npy = 0
        for idx, case in enumerate(cases):
            raw = model.reconstruct(case)
            if not isinstance(raw, dict):
                raise TypeError(f"Case {idx}: reconstruct must return dict, got {type(raw).__name__}")
            for req in ("mass", "bonds", "poses", "labels"):
                if req not in raw:
                    raise KeyError(f"Case {idx}: missing key '{req}'")
            mass = np.asarray(raw["mass"])
            bonds = np.asarray(raw["bonds"])
            poses = np.asarray(raw["poses"])
            labels = np.asarray(raw["labels"])
            item = {"mass": mass, "bonds": bonds, "poses": poses, "labels": labels}
            nbytes = npy_total_bytes(item)
            if nbytes > max_npy:
                max_npy = nbytes
            item["npy_bytes"] = nbytes
            outputs.append(item)

        payload["ok"] = True
        payload["outputs"] = outputs
        payload["max_npy_bytes"] = max_npy
    except Exception:
        payload["error"] = traceback.format_exc()

    payload["wall_sec"] = time.perf_counter() - t_start
    # On Linux, ru_maxrss is in KiB
    payload["peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    with open(out_path, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("dispatch", "run"), required=True)
    ap.add_argument("--in-file", default=None)
    ap.add_argument("--out-file", required=True)
    args = ap.parse_args()
    if args.mode == "dispatch":
        run_dispatch_probe(args.out_file)
    else:
        run_cases(args.in_file, args.out_file)


if __name__ == "__main__":
    main()
