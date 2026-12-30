import os
import json
import argparse
import numpy as np
from .probability import from_reads
from .engine import CltEngine


def run_pipeline(input_npz, output_dir, threads=1, seed=0):
    """Starter single-cell lineage tree and genotype inference pipeline.
    Currently uses fixed-parameter Binomial genotype probabilities (ado=0.2, seqerr=0.01),
    no doublet modeling, no per-cell/per-site noise calibration, and the starter C++ engine.
    """
    os.makedirs(output_dir, exist_ok=True)
    data = np.load(input_npz, allow_pickle=False)
    ref_counts = data["ref_counts"]
    alt_counts = data["alt_counts"]
    cell_names = [str(x) for x in data["cell_names"].tolist()]
    site_names = [str(x) for x in data["site_names"].tolist()]

    reads = np.stack([ref_counts, alt_counts], axis=-1)
    gp = from_reads(
        reads,
        ado=0.2,
        seqerr=0.01,
        posterior=True,
        cell_names=cell_names,
        site_names=site_names,
    )
    # Guard any NaN produced by starter fixed-parameter probability overflow/underflow
    gp.probs = np.where(np.isfinite(gp.probs), gp.probs, 0.5)

    engine = CltEngine(threads=threads, spr=True)
    tree, imp_df, ml = engine.infer(gp)

    with open(os.path.join(output_dir, "tree.nwk"), "w", encoding="utf-8") as f:
        f.write(tree.output() + "\n")

    geno_arr = imp_df.loc[site_names, cell_names].to_numpy(dtype=np.int8)
    np.save(os.path.join(output_dir, "genotypes.npy"), geno_arr)

    meta = {
        "doublets": [],
        "singlet_log_likelihood": float(ml),
        "engine_invocations": 1,
    }
    with open(os.path.join(output_dir, "doublets.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def main():
    parser = argparse.ArgumentParser(
        description="Single-cell lineage tree and somatic genotype inference pipeline."
    )
    parser.add_argument("--input", required=True, help="Input .npz read-count archive")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--threads", type=int, default=1, help="Number of worker threads")
    parser.add_argument("--seed", type=int, default=0, help="Deterministic RNG seed")
    args = parser.parse_args()
    run_pipeline(args.input, args.output, threads=args.threads, seed=args.seed)


if __name__ == "__main__":
    main()
