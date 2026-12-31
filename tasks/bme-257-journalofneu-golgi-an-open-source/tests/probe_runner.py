"""Subprocess interface, immutability, edge-case, and determinism probe runner."""
from __future__ import annotations

import inspect
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, "/workspace")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import phantom_gen as pg
import pipeline
import selectivity
import smoke
import steering


def _snapshot(obj: dict) -> dict[str, bytes]:
    return {k: np.asarray(v).tobytes() for k, v in obj.items()}


def _check_unchanged(before: dict[str, bytes], obj: dict, label: str) -> None:
    for k, raw in before.items():
        if np.asarray(obj[k]).tobytes() != raw:
            raise AssertionError(f"{label} mutated input array '{k}'")


def _validate_outputs(out: dict, E: int, F: int, label: str) -> None:
    expected = {
        "mix": (E, 4),
        "gain": (E, 20),
        "rho": (F,),
        "tau": (F,),
    }
    if set(out.keys()) != set(expected.keys()):
        raise AssertionError(f"{label}: unexpected keys {sorted(out.keys())}")
    for k, shp in expected.items():
        arr = out[k]
        if not isinstance(arr, np.ndarray):
            raise AssertionError(f"{label}.{k}: not a numpy ndarray ({type(arr)})")
        if arr.dtype != np.float64:
            raise AssertionError(f"{label}.{k}: expected float64, got {arr.dtype}")
        if arr.shape != shp:
            raise AssertionError(f"{label}.{k}: expected shape {shp}, got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise AssertionError(f"{label}.{k}: non-finite values detected")

    mix = out["mix"]
    gain = out["gain"]
    rho = out["rho"]
    tau = out["tau"]

    if np.any(mix < 0.0) or np.any(mix > 1.0):
        raise AssertionError(f"{label}.mix out of [0, 1]: [{mix.min()}, {mix.max()}]")
    if float(np.max(np.abs(mix.sum(axis=1) - 1.0))) > 1e-7:
        raise AssertionError(f"{label}.mix row sum error > 1e-7")
    if np.any(gain < 0.2) or np.any(gain > 3.5):
        raise AssertionError(f"{label}.gain out of [0.2, 3.5]: [{gain.min()}, {gain.max()}]")
    if float(np.max(np.abs(gain.mean(axis=1) - 1.0))) > 1e-7:
        raise AssertionError(f"{label}.gain row mean error > 1e-7")
    if np.any(rho < 0.5) or np.any(rho > 180.0):
        raise AssertionError(f"{label}.rho out of [0.5, 180]: [{rho.min()}, {rho.max()}]")
    if np.any(tau < 15.0) or np.any(tau > 1200.0):
        raise AssertionError(f"{label}.tau out of [15, 1200]: [{tau.min()}, {tau.max()}]")

    # Verify uncompressed NPZ size <= 65536 bytes
    buf = io.BytesIO()
    np.savez(buf, **out)
    raw_bytes = buf.getvalue()
    if len(raw_bytes) > 65536:
        raise AssertionError(f"{label}: NPZ size {len(raw_bytes)} > 65536")
    buf.seek(0)
    with zipfile.ZipFile(buf, "r") as zf:
        for info in zf.infolist():
            if info.compress_type != zipfile.ZIP_STORED:
                raise AssertionError(f"{label}: NPZ entry {info.filename} is compressed")


def _run_staged(study: dict, label: str) -> dict[str, np.ndarray]:
    study_snap = _snapshot(study)
    bank, offsets = steering.load_af(study["xyz"], study["lengths"], study["ve"])
    bank_raw = bank.tobytes()
    offsets_raw = offsets.tobytes()

    cal_ret = steering.calibrate(bank, offsets, study)
    if not isinstance(cal_ret, tuple) or len(cal_ret) != 3:
        raise AssertionError(f"{label}: calibrate must return 3-tuple (mix, gain, state)")
    mix, gain, state = cal_ret
    if bank.tobytes() != bank_raw:
        raise AssertionError(f"{label}: calibrate mutated bank")
    if offsets.tobytes() != offsets_raw:
        raise AssertionError(f"{label}: calibrate mutated offsets")
    _check_unchanged(study_snap, study, f"{label}.calibrate")

    peak = steering.drives(bank, offsets, mix, gain, study["pattern"])
    peak_raw = peak.tobytes()
    exc_ret = selectivity.excitability(peak, study, state)
    if not isinstance(exc_ret, tuple) or len(exc_ret) != 2:
        raise AssertionError(f"{label}: excitability must return 2-tuple (rho, tau)")
    rho, tau = exc_ret
    if peak.tobytes() != peak_raw:
        raise AssertionError(f"{label}: excitability mutated peak")
    _check_unchanged(study_snap, study, f"{label}.excitability")

    out = dict(mix=mix, gain=gain, rho=rho, tau=tau)
    E, F, _ = study["measured"].shape
    _validate_outputs(out, E, F, label)
    return out


def main() -> None:
    report_path = Path(sys.argv[1])
    cases = []

    def run_case(name: str, fn):
        try:
            detail = fn()
            cases.append({"name": name, "passed": True, "detail": detail})
            return True
        except Exception as exc:
            cases.append({"name": name, "passed": False, "detail": f"{type(exc).__name__}: {exc}"})
            return False

    # 1. Callable signatures (3 positional arguments)
    def check_signatures():
        if not callable(steering.calibrate):
            raise AssertionError("steering.calibrate not callable")
        if not callable(selectivity.excitability):
            raise AssertionError("selectivity.excitability not callable")
        for fn, nm in [(steering.calibrate, "steering.calibrate"), (selectivity.excitability, "selectivity.excitability")]:
            sig = inspect.signature(fn)
            sig.bind(None, None, None)
        return "3-arg positional signatures verified"

    run_case("callable_signatures", check_signatures)

    # 2. Public smoke fixture
    def check_public_fixture():
        st = smoke.fixture()
        out_staged = _run_staged(st, "public_fixture")
        out_pipe = pipeline.run(st)
        _validate_outputs(out_pipe, 1, 4, "public_fixture_pipeline")
        for k in ("mix", "gain", "rho", "tau"):
            diff = float(np.max(np.abs(out_staged[k] - out_pipe[k])))
            if diff > 1e-9:
                raise AssertionError(f"public_fixture staged vs pipeline mismatch on {k}: {diff}")
        return "public fixture valid and consistent"

    run_case("public_fixture", check_public_fixture)

    # 3. Full-size probes + immutability + missingness stress + repeat determinism
    (p1_study, _), (p2_study, _) = pg.generate_probes()
    p1_out_first = {}

    def check_probe1():
        nonlocal p1_out_first
        p1_out_first = _run_staged(p1_study, "probe1")
        return "probe1 valid and inputs immutable"

    ok1 = run_case("probe1_standard", check_probe1)

    def check_probe2():
        # Confirm stress probe actually has >=40 missing slots in a sweep
        max_miss_sweep = int(np.isnan(p2_study["measured"]).sum(axis=1).max())
        if max_miss_sweep < 40:
            raise AssertionError(f"internal error: probe2 max missing slots {max_miss_sweep} < 40")
        _run_staged(p2_study, "probe2_stress")
        return f"probe2 stress valid (max missing slots in a sweep={max_miss_sweep})"

    run_case("probe2_missingness_stress", check_probe2)

    def check_probe1_repeat():
        if not ok1:
            raise AssertionError("probe1 first run failed; cannot check repeat determinism")
        p1_out_second = _run_staged(p1_study, "probe1_repeat")
        max_diffs = {}
        for k in ("mix", "gain", "rho", "tau"):
            d = float(np.max(np.abs(p1_out_second[k] - p1_out_first[k])))
            max_diffs[k] = d
            if d > 1e-9:
                raise AssertionError(f"repeat determinism failed on {k}: max diff {d:.3e} > 1e-9")
        return f"repeat determinism verified (max_diffs={max_diffs})"

    run_case("probe1_repeat_determinism", check_probe1_repeat)

    all_passed = all(c["passed"] for c in cases)
    report_path.write_text(json.dumps({"passed": all_passed, "cases": cases}, indent=2))
    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
