#!/usr/bin/env python3
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from regime_gen import REGIMES, format_regime, score_output

LIMITS_POOLED = {"Location": 0.326, "Path": 0.605, "Minor": 0.735, "Transmission": 0.148, "Dosage": 0.246}
LIMITS_STD = {"Location": 0.325, "Path": 0.626, "Minor": 0.742, "Transmission": 0.168, "Dosage": 0.306}
LIMITS_EXT = {"Location": 0.415, "Path": 0.812, "Minor": 1.010, "Transmission": 0.245, "Dosage": 0.400}
EXT_IDS = {2, 5, 7, 10}

ENV_SRC = Path("/workspace/src")
CONTROLS_DIR = Path("/controls")


def get_prefix(path: Path) -> str:
    txt = path.read_text()
    marker = '#include "kernel.hpp"\n'
    idx = txt.index(marker)
    return txt[: idx + len(marker)]


def build_variant(name: str, seq_body: Path | None, aln_body: Path | None, out_bin: Path):
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        for f in ENV_SRC.iterdir():
            shutil.copy2(f, td_path / f.name)
        if seq_body is not None:
            pref = get_prefix(ENV_SRC / "sequence_utils.cpp")
            (td_path / "sequence_utils.cpp").write_text(pref + seq_body.read_text())
        if aln_body is not None:
            pref = get_prefix(ENV_SRC / "alignment_utils.cpp")
            (td_path / "alignment_utils.cpp").write_text(pref + aln_body.read_text())
        cpps = sorted(p.name for p in td_path.glob("*.cpp"))
        cmd = ["g++", "-O3", "-DNDEBUG", "-std=c++17", *cpps, "-o", str(out_bin)]
        subprocess.run(cmd, cwd=td, check=True)


def main():
    n_fam = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    only = set(sys.argv[2].split(",")) if len(sys.argv) > 2 else None
    variants = [
        ("blind_ref", CONTROLS_DIR / "blind_reference/extend_body.cpp", CONTROLS_DIR / "blind_reference/resolve_body.cpp"),
        ("strong_em_decoupled", CONTROLS_DIR / "blind_reference/extend_body.cpp", CONTROLS_DIR / "control_strong_competent_baseline/resolve_body.cpp"),
        ("strong_ungapped", CONTROLS_DIR / "control_strong_ungapped_exact_family/extend_body.cpp", CONTROLS_DIR / "blind_reference/resolve_body.cpp"),
        ("strong_map_trio", CONTROLS_DIR / "blind_reference/extend_body.cpp", CONTROLS_DIR / "control_strong_map_trio/resolve_body.cpp"),
        ("decoupled_static", CONTROLS_DIR / "control_decoupled_static/extend_body.cpp", CONTROLS_DIR / "control_decoupled_static/resolve_body.cpp"),
        ("nop", None, None),
    ]
    if only:
        variants = [v for v in variants if v[0] in only]

    bin_dir = Path("/tmp/cal_bins")
    bin_dir.mkdir(parents=True, exist_ok=True)
    bins = {}
    for name, sb, ab in variants:
        out_bin = bin_dir / name
        build_variant(name, sb, ab, out_bin)
        bins[name] = out_bin

    # Generate all 12 regimes once
    datasets = []
    t0 = time.monotonic()
    for spec in REGIMES:
        seed = 20260701 + spec.regime_id * 10007
        inp, truths = format_regime(spec, n_fam, seed)
        datasets.append((spec, inp, truths))
    print(f"Generated {len(REGIMES)} x {n_fam} families in {time.monotonic() - t0:.2f}s\n")

    for name, _, _ in variants:
        t_start = time.monotonic()
        pooled = {"loc_sum": 0.0, "path_sum": 0.0, "minor_sum": 0.0, "trans_sum": 0.0, "dosage_sum": 0.0,
                  "n_frag": 0, "n_minor": 0, "n_trans": 0, "n_dosage": 0}
        fail_regimes = 0
        fail_metrics = set()
        print(f"=== {name} ===")
        print(f"{'Reg':>3} {'Tier':<4} {'Loc':>7} {'Path':>7} {'Minor':>7} {'Trans':>7} {'Dos':>7}  Status")
        for spec, inp, truths in datasets:
            proc = subprocess.run([str(bins[name])], input=inp, text=True, capture_output=True, check=True)
            res, err = score_output(proc.stdout, truths)
            assert err is None, f"{name} reg {spec.regime_id}: {err}"
            for k in pooled:
                pooled[k] += res[k]
            lim = LIMITS_EXT if spec.regime_id in EXT_IDS else LIMITS_STD
            failed = [m for m in ("Location", "Path", "Minor", "Transmission", "Dosage") if res[m] > lim[m]]
            if failed:
                fail_regimes += 1
                fail_metrics.update(failed)
            st = "PASS" if not failed else "FAIL(" + ",".join(m[:3] for m in failed) + ")"
            print(f"{spec.regime_id:>3} {spec.tier[:4]:<4} {res['Location']:7.4f} {res['Path']:7.4f} {res['Minor']:7.4f} {res['Transmission']:7.4f} {res['Dosage']:7.4f}  {st}")

        p_metrics = {
            "Location": pooled["loc_sum"] / pooled["n_frag"],
            "Path": pooled["path_sum"] / pooled["n_frag"],
            "Minor": pooled["minor_sum"] / pooled["n_minor"],
            "Transmission": pooled["trans_sum"] / pooled["n_trans"],
            "Dosage": pooled["dosage_sum"] / pooled["n_dosage"],
        }
        p_fail = [m for m in p_metrics if p_metrics[m] > LIMITS_POOLED[m]]
        headrooms = {m: (LIMITS_POOLED[m] - p_metrics[m]) / LIMITS_POOLED[m] * 100.0 for m in p_metrics}
        print(f"POOL     {p_metrics['Location']:7.4f} {p_metrics['Path']:7.4f} {p_metrics['Minor']:7.4f} {p_metrics['Transmission']:7.4f} {p_metrics['Dosage']:7.4f}  "
              f"{'PASS' if not p_fail else 'FAIL(' + ','.join(m[:3] for m in p_fail) + ')'}")
        print(f"HEADROOM {headrooms['Location']:6.1f}% {headrooms['Path']:6.1f}% {headrooms['Minor']:6.1f}% {headrooms['Transmission']:6.1f}% {headrooms['Dosage']:6.1f}%  "
              f"time={time.monotonic()-t_start:.2f}s fail_regimes={fail_regimes}\n")


if __name__ == "__main__":
    main()
