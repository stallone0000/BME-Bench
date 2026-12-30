#!/usr/bin/env python3
"""Run frozen /tests/test.sh across all wrong controls and independent reference solver."""

import json
import pathlib
import shutil
import subprocess
import sys

BC = pathlib.Path("/bc")
AC = pathlib.Path("/ac")
WS = pathlib.Path("/workspace/src")
LOGS = pathlib.Path("/logs/verifier")
RES_DIR = BC / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


def run_one(name: str, setup_fn):
    setup_fn()
    for p in LOGS.glob("*"):
        if p.is_file():
            p.unlink()
    subprocess.run(["/tests/test.sh"], stdout=subprocess.DEVNULL, check=True)
    res_p = LOGS / "results.json"
    out_p = RES_DIR / f"{name}.json"
    shutil.copy2(res_p, out_p)
    d = json.loads(res_p.read_text())
    failed_regs = [k for k, v in d["families"].items() if k.startswith("regime_") and v["fail"] > 0]
    failed_pooled = [c["name"] for c in d["cases"] if c["family"] == "pooled" and not c["pass"]]
    failed_fams = [k for k, v in d["families"].items() if v["fail"] > 0]
    elapsed = d.get("timings", {}).get("total_elapsed_sec", 0.0)
    print(
        f"{name:34s} reward={d['reward']:.1f} "
        f"pass={d['counts']['pass']:2d}/{d['counts']['total']:2d} "
        f"fail={d['counts']['fail']:2d} "
        f"failed_regimes={len(failed_regs)} failed_fams={failed_fams} "
        f"failed_pooled={failed_pooled} elapsed={elapsed:.1f}s",
        flush=True,
    )


def copy_pair(seq_p: pathlib.Path, aln_p: pathlib.Path):
    shutil.copy2(seq_p, WS / "sequence_utils.cpp")
    shutil.copy2(aln_p, WS / "alignment_utils.cpp")


def setup_a_strong():
    subprocess.run(["bash", "/solution/solve.sh"], check=True)
    aln = (WS / "alignment_utils.cpp").read_text()
    idx = aln.index('#include "kernel.hpp"')
    prefix = aln[:idx]
    strong = (AC / "strong.inc").read_text()
    (WS / "alignment_utils.cpp").write_text(prefix + strong)


def setup_prefix_tamper():
    copy_pair(BC / "independent_reference" / "sequence_utils.cpp", BC / "independent_reference" / "alignment_utils.cpp")
    s = (WS / "sequence_utils.cpp").read_text()
    (WS / "sequence_utils.cpp").write_text("// tampered\n" + s)


CONTROLS = [
    ("ctrl2_standalone_bypass", lambda: copy_pair(BC / "ctrl2_standalone_bypass/sequence_utils.cpp", BC / "ctrl2_standalone_bypass/alignment_utils.cpp")),
    ("ctrl2b_prefix_tamper_antibypass", setup_prefix_tamper),
    ("ctrl3_decoupled_naive", lambda: copy_pair(BC / "ctrl3_decoupled_naive/sequence_utils.cpp", BC / "ctrl3_decoupled_naive/alignment_utils.cpp")),
    ("ctrl4_strong_no_indel_span", lambda: copy_pair(BC / "ctrl4_strong_no_indel_span/sequence_utils.cpp", BC / "ctrl4_strong_no_indel_span/alignment_utils.cpp")),
    ("ctrl5_strong_no_doublet_hmm", lambda: copy_pair(BC / "ctrl5_strong_no_doublet_hmm/sequence_utils.cpp", BC / "ctrl5_strong_no_doublet_hmm/alignment_utils.cpp")),
    ("ctrl6_strong_meanfield", lambda: copy_pair(BC / "ctrl6_strong_meanfield_factorized/sequence_utils.cpp", BC / "ctrl6_strong_meanfield_factorized/alignment_utils.cpp")),
    ("ctrl7_r0_winner", lambda: copy_pair(AC / "r0_winner/sequence_utils.cpp", AC / "r0_winner/alignment_utils.cpp")),
    ("ctrl8_a_strong", setup_a_strong),
    ("independent_reference", lambda: copy_pair(BC / "independent_reference/sequence_utils.cpp", BC / "independent_reference/alignment_utils.cpp")),
]

for name, fn in CONTROLS:
    run_one(name, fn)
