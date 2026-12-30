#!/usr/bin/env python3
"""Fast calibration harness for Role B hidden regimes inside container."""
import concurrent.futures
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time

N_FAM = int(sys.argv[1]) if len(sys.argv) > 1 else 800
SOLVERS = sys.argv[2:] if len(sys.argv) > 2 else ["oracle", "ctrl8", "ctrl4", "ctrl6"]

WS = pathlib.Path("/workspace/src")
BC = pathlib.Path("/bc")
AC = pathlib.Path("/ac")
TESTS = pathlib.Path("/tests")

LIMITS = {
    0: [0.1127, 0.1818, 0.2860, 0.2117, 0.3218, 0.5039],
    1: [0.1009, 0.1614, 0.2320, 0.1962, 0.3574, 0.5974],
    2: [0.1338, 0.2237, 0.3620, 0.2522, 0.4140, 0.6924],
    3: [0.1491, 0.2432, 0.3979, 0.2678, 0.4209, 0.7023],
    4: [0.1537, 0.2589, 0.3580, 0.2816, 0.4833, 0.8251],
    5: [0.1455, 0.2430, 0.4378, 0.2756, 0.4324, 0.7342],
    "pooled": [0.1326, 0.2187, 0.3333, 0.2508, 0.4143, 0.6941],
}
METRICS = ["loc", "path", "min", "mix", "trn", "dos"]
CPPS = ["alignment_utils.cpp", "driver.cpp", "sequence_utils.cpp", "sketch.cpp", "sketch_cache.cpp"]


def compile_solver(tmp: pathlib.Path, name: str) -> pathlib.Path:
    sdir = tmp / f"src_{name}"
    shutil.copytree(WS, sdir)
    if name == "oracle":
        # Splice /solution/ends.inc and /solution/infer.inc into sdir
        for fn, inc in [("sequence_utils.cpp", "/solution/ends.inc"), ("alignment_utils.cpp", "/solution/infer.inc")]:
            txt = (sdir / fn).read_text()
            idx = txt.index('#include "kernel.hpp"')
            (sdir / fn).write_text(txt[:idx] + pathlib.Path(inc).read_text())
    elif name == "ctrl8":
        for fn, inc in [("sequence_utils.cpp", "/solution/ends.inc"), ("alignment_utils.cpp", str(AC / "strong.inc"))]:
            txt = (sdir / fn).read_text()
            idx = txt.index('#include "kernel.hpp"')
            (sdir / fn).write_text(txt[:idx] + pathlib.Path(inc).read_text())
    elif name == "ctrl4":
        shutil.copy2(BC / "ctrl4_strong_no_indel_span/sequence_utils.cpp", sdir / "sequence_utils.cpp")
        shutil.copy2(BC / "ctrl4_strong_no_indel_span/alignment_utils.cpp", sdir / "alignment_utils.cpp")
    elif name == "ctrl6":
        shutil.copy2(BC / "ctrl6_strong_meanfield_factorized/sequence_utils.cpp", sdir / "sequence_utils.cpp")
        shutil.copy2(BC / "ctrl6_strong_meanfield_factorized/alignment_utils.cpp", sdir / "alignment_utils.cpp")
    elif name == "ctrl5":
        shutil.copy2(BC / "ctrl5_strong_no_doublet_hmm/sequence_utils.cpp", sdir / "sequence_utils.cpp")
        shutil.copy2(BC / "ctrl5_strong_no_doublet_hmm/alignment_utils.cpp", sdir / "alignment_utils.cpp")
    elif name == "indref":
        shutil.copy2(BC / "independent_reference/sequence_utils.cpp", sdir / "sequence_utils.cpp")
        shutil.copy2(BC / "independent_reference/alignment_utils.cpp", sdir / "alignment_utils.cpp")
    else:
        raise ValueError(name)
    out_bin = tmp / f"bin_{name}"
    subprocess.run(["g++", "-O3", "-DNDEBUG", "-std=c++17", *[str(sdir / c) for c in CPPS], "-o", str(out_bin)], check=True)
    return out_bin


def main():
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="bme210_cal_"))
    try:
        vcore = tmp / "vcore"
        subprocess.run(["g++", "-O3", "-DNDEBUG", "-std=c++17", str(TESTS / "verifier_core.cpp"), "-o", str(vcore)], check=True)
        bins = {s: compile_solver(tmp, s) for s in SOLVERS}

        # Generate regimes
        for r in range(6):
            subprocess.run([str(vcore), "gen-regime", str(r), str(N_FAM), str(tmp / f"r{r}.in"), str(tmp / f"r{r}.bin")], check=True)

        for s in SOLVERS:
            t0 = time.monotonic()
            pooled = {k: 0.0 for k in ["loc_sum", "path_sum", "minor_sum", "mixed_sum", "trans_sum", "dos_sum",
                                        "n_frag", "n_minor", "n_mixed", "n_trans", "n_dos"]}
            print(f"\n=== {s} (N_FAM={N_FAM}) ===")
            print(f"{'Reg':>6s} | " + " | ".join(f"{m:>11s}" for m in METRICS) + " | status")

            def run_r(r):
                out_p = tmp / f"{s}_r{r}.out"
                with open(tmp / f"r{r}.in", "rb") as fin, open(out_p, "wb") as fout:
                    subprocess.run([str(bins[s])], stdin=fin, stdout=fout, check=True)
                raw = subprocess.check_output([str(vcore), "score", str(tmp / f"r{r}.bin"), str(out_p)], text=True)
                out_p.unlink(missing_ok=True)
                return r, json.loads(raw)

            res_map = {}
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                for r, res in pool.map(lambda rr: run_r(rr), range(6)):
                    res_map[r] = res

            fail_regs = 0
            for r in range(6):
                res = res_map[r]
                for k in pooled:
                    pooled[k] += res[k]
                vals = [res["loc_sum"]/res["n_frag"], res["path_sum"]/res["n_frag"],
                        res["minor_sum"]/res["n_minor"], res["mixed_sum"]/res["n_mixed"],
                        res["trans_sum"]/res["n_trans"], res["dos_sum"]/res["n_dos"]]
                lims = LIMITS[r]
                hrs = [(1.0 - v/l)*100.0 for v, l in zip(vals, lims)]
                ok = all(v <= l for v, l in zip(vals, lims))
                if not ok:
                    fail_regs += 1
                cells = [f"{h:+6.1f}%{'*' if v>l else ' '}" for v, l, h in zip(vals, lims, hrs)]
                print(f"{'R'+str(r):>6s} | " + " | ".join(f"{c:>11s}" for c in cells) + f" | {'PASS' if ok else 'FAIL'}")

            pvals = [pooled["loc_sum"]/pooled["n_frag"], pooled["path_sum"]/pooled["n_frag"],
                     pooled["minor_sum"]/pooled["n_minor"], pooled["mixed_sum"]/pooled["n_mixed"],
                     pooled["trans_sum"]/pooled["n_trans"], pooled["dos_sum"]/pooled["n_dos"]]
            plims = LIMITS["pooled"]
            phrs = [(1.0 - v/l)*100.0 for v, l in zip(pvals, plims)]
            pok = all(v <= l for v, l in zip(pvals, plims))
            cells = [f"{h:+6.1f}%{'*' if v>l else ' '}" for v, l, h in zip(pvals, plims, phrs)]
            print(f"{'POOL':>6s} | " + " | ".join(f"{c:>11s}" for c in cells) + f" | {'PASS' if pok else 'FAIL'}  (fail_regs={fail_regs}/6, dt={time.monotonic()-t0:.1f}s)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
