import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .reconstruct import reconstruct


def run_pipeline(input_npz, output_dir, threads=1, seed=0):
    """Build the atlas in original site and cell order."""
    with np.load(input_npz, allow_pickle=False) as data:
        names = data["cell_names"].tolist()
        # Every tie is resolved in input order, so the search needs no RNG.
        with threadpool_limits(limits=threads, user_api="blas"):
            tree, genotypes, doublets = reconstruct(data["ref_counts"], data["alt_counts"],
                                                    names, threads)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "tree.nwk").write_text(tree + "\n", encoding="utf-8")
    np.save(output / "genotypes.npy", genotypes)
    (output / "doublets.json").write_text(json.dumps({"doublets": doublets}, indent=2) + "\n",
                                         encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Reconstruct a single-cell lineage atlas.")
    parser.add_argument("--input", required=True, help="Input .npz read-count archive")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--threads", type=int, default=1, help="Number of worker threads")
    parser.add_argument("--seed", type=int, default=0, help="Seed accepted for reproducible runs")
    args = parser.parse_args()
    run_pipeline(args.input, args.output, threads=args.threads, seed=args.seed)


if __name__ == "__main__":
    main()
