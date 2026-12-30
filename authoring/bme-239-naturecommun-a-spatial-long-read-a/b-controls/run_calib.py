"""Run calibration across all 12 regimes (3 panels each) for blind_ref and wrong controls."""
import sys
import time
import types
import importlib

sys.path.insert(0, "/workspace")
sys.path.insert(0, "/bcontrols")

import anchors
import families
import sim
import metrics


def run_solver(mod_name: str, panels):
    mod = importlib.import_module(mod_name)
    # Dynamically wire Caller and Filter into pipeline-equivalent execution
    t0 = time.perf_counter()
    regime_means = []
    for r_idx, reg_panels in enumerate(panels):
        p_scores = []
        for wl, reads, truth in reg_panels:
            detector = mod.Caller(wl)
            reducer = mod.Filter()
            genes = {}
            for i, (gene, blocks, s, q) in enumerate(reads):
                span = blocks[-1][1] - blocks[0][0]
                ev = anchors.BarcodeDetector.find_barcode_umi(detector, i, s, q, span)
                genes.setdefault(gene, []).append(
                    families.ReadAssignment(i, span, tuple(map(tuple, blocks)), ev)
                )
            out = []
            for grp in genes.values():
                out.extend(families.UMIFilter._process_duplicates(reducer, grp))
            sc = metrics.score_panel(wl, reads, truth, out)
            p_scores.append(sc)
        rm = {
            k: sum(ps[k] for ps in p_scores) / 3.0
            for k in ("spatial", "identity", "family", "phantom", "lost_rep")
        }
        regime_means.append(rm)
    dt = time.perf_counter() - t0
    agg = metrics.aggregate_regimes(regime_means)
    passed, fails = metrics.check_pass(regime_means, agg)
    return regime_means, agg, passed, fails, dt


def main():
    print("Generating 36 panels (12 regimes x 3)...")
    t0 = time.perf_counter()
    panels = []
    total_reads = 0
    total_mols = 0
    for r_idx, cfg in enumerate(sim.REGIMES):
        reg_p = []
        for p_idx in range(3):
            seed = 20261230 + r_idx * 100 + p_idx
            wl, reads, truth = sim.generate_panel(cfg, seed)
            reg_p.append((wl, reads, truth))
            total_reads += len(reads)
            total_mols += len(set(truth))
        panels.append(reg_p)
    print(f"Generated 36 panels ({total_reads} reads, {total_mols} molecules) in {time.perf_counter()-t0:.2f}s")

    for name in ("ctrl3_naive", "ctrl4_strong_classical", "blind_ref"):
        print(f"\n=== Evaluating {name} ===")
        rms, agg, passed, fails, dt = run_solver(name, panels)
        print(f"Time: {dt:.2f}s | PASS: {passed} | Fails ({len(fails)}): {fails[:8]}")
        print(f"  AGG: sp={agg['spatial']:.5f} (<=0.0187) | id={agg['identity']:.5f} (<=0.05625) | "
              f"fam={agg['family']:.5f} (<=0.0301) | ph={agg['phantom']:.5f} (<=0.155) | lr={agg['lost_rep']:.5f} (<=0.133)")
        for idx, rm in enumerate(rms):
            rname = sim.REGIMES[idx]["name"]
            print(f"  {rname:30s}: sp={rm['spatial']:.4f} id={rm['identity']:.4f} "
                  f"fam={rm['family']:.4f} ph={rm['phantom']:.4f} lr={rm['lost_rep']:.4f}")


if __name__ == "__main__":
    main()
