"""Isolated-mode candidate worker (invoked via python3 -I)."""
import inspect
import io
import json
import os
import resource
import sys
import time
import numpy as np

# Put /workspace on sys.path (isolated mode excludes CWD and PYTHONPATH)
sys.path.insert(0, "/workspace")

KEYS = ("xyz", "kinds", "graph", "pocket", "prior", "time", "scale", "obs", "simplex")
MAX_CASE_BYTES = 1024 * 1024  # 1 MiB plain uncompressed NumPy array limit


def serialized_size_bytes(arrs):
    total = 0
    for a in arrs:
        buf = io.BytesIO()
        np.save(buf, a, allow_pickle=False)
        total += buf.tell()
    return total


def run_worker(suite_npz, out_npz, audit_json, do_runtime_audit=True):
    t_start = time.perf_counter()
    audit = dict(
        import_ok=False,
        bfn_subclass=False,
        reconstruct_unmodified=False,
        signatures_ok=False,
        dispatch_spy_ok=False,
        max_case_bytes=0,
        oversize_cases=0,
        num_cases=0,
        elapsed_sec=0.0,
        peak_rss_mib=0.0,
        error=None,
    )

    try:
        from core.models.bridge import BFNBase
        from core.models.model import ScoreModel
        audit["import_ok"] = True

        # Check inheritance and unmodified reconstruct method
        audit["bfn_subclass"] = issubclass(ScoreModel, BFNBase)
        rec_fn = ScoreModel.reconstruct
        rec_code = rec_fn.__code__
        audit["reconstruct_unmodified"] = (
            rec_code.co_firstlineno == 27
            and "GaussianSmearing" in rec_code.co_names
            and "interdependency_modeling" in rec_code.co_names
            and "sample" in rec_code.co_names
        )

        sig_im = list(inspect.signature(ScoreModel.interdependency_modeling).parameters.keys())
        sig_sa = list(inspect.signature(ScoreModel.sample).parameters.keys())
        audit["signatures_ok"] = (
            sig_im == ["self", "case"] and sig_sa == ["self", "case", "contacts", "mass", "bonds"]
        )

        # Load input suite
        data = np.load(suite_npz, allow_pickle=False)
        num_cases = int(data["num_cases"])
        audit["num_cases"] = num_cases

        # Construct candidate model without arguments
        model = ScoreModel()

        # Verify reconstruct genuinely dispatches through GaussianSmearing -> interdependency_modeling -> sample
        if do_runtime_audit and num_cases > 0:
            c0 = {k: data[f"c0_{k}"].copy() for k in KEYS}
            called = {"im": False, "sa": False, "contacts_match": False}
            xyz0, pock0 = c0["xyz"], c0["pocket"]
            diff0 = xyz0[:, :, None, :] - pock0[None, None, :, :]
            d0 = np.sqrt(np.sum(diff0 * diff0, axis=-1))
            ref_con0 = np.exp(-0.5 * (d0 - 3.5) ** 2)

            class _SpyModel(ScoreModel):
                def interdependency_modeling(self, case):
                    called["im"] = True
                    H, N = case["xyz"].shape[0], case["obs"].shape[0]
                    return np.zeros((H, N, N), dtype=np.float64), np.zeros((N, N), dtype=np.float64)

                def sample(self, case, contacts, mass, bonds):
                    called["sa"] = True
                    con = np.asarray(contacts, dtype=np.float64)
                    if con.shape == ref_con0.shape and np.max(np.abs(con - ref_con0)) < 1e-11:
                        called["contacts_match"] = True
                    N = case["obs"].shape[0]
                    return np.zeros(8, dtype=np.int64), np.tile(np.arange(N, dtype=np.int64), (8, 1))

            _SpyModel().reconstruct(c0)
            audit["dispatch_spy_ok"] = bool(called["im"] and called["sa"] and called["contacts_match"])

        out_arrays = {"num_cases": np.array(num_cases, dtype=np.int64)}
        max_bytes = 0
        oversize = 0

        for idx in range(num_cases):
            case = {k: data[f"c{idx}_{k}"].copy() for k in KEYS}
            res = model.reconstruct(case)
            if not isinstance(res, dict):
                raise TypeError(f"Case {idx}: reconstruct must return dict, got {type(res).__name__}")
            for req in ("mass", "bonds", "poses", "labels"):
                if req not in res:
                    raise KeyError(f"Case {idx}: missing key '{req}'")
            mass = np.asarray(res["mass"])
            bonds = np.asarray(res["bonds"])
            poses = np.asarray(res["poses"])
            labels = np.asarray(res["labels"])

            cbytes = serialized_size_bytes((mass, bonds, poses, labels))
            if cbytes > max_bytes:
                max_bytes = cbytes
            if cbytes > MAX_CASE_BYTES:
                oversize += 1

            out_arrays[f"o{idx}_mass"] = mass
            out_arrays[f"o{idx}_bonds"] = bonds
            out_arrays[f"o{idx}_poses"] = poses
            out_arrays[f"o{idx}_labels"] = labels

        np.savez(out_npz, **out_arrays)
        audit["max_case_bytes"] = int(max_bytes)
        audit["oversize_cases"] = int(oversize)

    except Exception as exc:
        audit["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        audit["elapsed_sec"] = float(time.perf_counter() - t_start)
        # Linux ru_maxrss is in KiB
        audit["peak_rss_mib"] = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
        with open(audit_json, "w") as f:
            json.dump(audit, f, indent=2)

    if audit["error"] is not None:
        sys.exit(1)


if __name__ == "__main__":
    suite_npz = sys.argv[1]
    out_npz = sys.argv[2]
    audit_json = sys.argv[3]
    do_audit = "--no-audit" not in sys.argv[4:]
    run_worker(suite_npz, out_npz, audit_json, do_runtime_audit=do_audit)
