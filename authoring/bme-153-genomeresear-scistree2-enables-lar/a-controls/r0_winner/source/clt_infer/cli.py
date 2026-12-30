import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from scipy.special import expit, softmax

try:
    from threadpoolctl import threadpool_limits
except ImportError:
    threadpool_limits = None

from .doublets import score_doublets
from .engine import CltEngine
from .read_model import ReadLikelihood
from .treeutils import from_newick


def _label_newick(nwk, names, *, prune=False):
    """Replace numeric native leaves, optionally suppressing pruned ancestors."""
    def render(node):
        if node.is_leaf():
            name = names[int(node.name) - 1]
            if prune:
                return name
            if not name or any(c.isspace() or c in "(),:;[]'" for c in name):
                return "'" + name.replace("'", "''") + "'"
            return name
        children = [value for ch in node.get_children() if (value := render(ch)) is not None]
        if len(children) < 2:
            return next(iter(children), None)
        return "(" + ",".join(children) + ")"

    return render(from_newick(nwk).root) + ";"


def _filter_artifacts(calls, odds, background):
    strength = np.sum(np.clip(odds, -11.5129, 11.5129) * calls, axis=1)
    threshold = np.where(background[:, 0] > 0.075, np.log1p(calls.shape[1]) + 1.5, 1.5)
    return np.where((strength > threshold)[:, None], calls, 0).astype(np.int8)


def _place_mutations(nwk, odds, background):
    """Use evidence from other sites to estimate relative mutation rates on branches."""
    tree = from_newick(nwk)
    branches = []

    def visit(node):
        indicator = np.zeros(odds.shape[1], dtype=np.int8)
        if node.is_leaf():
            indicator[int(node.name) - 1] = 1
        else:
            for child in node.get_children():
                indicator += visit(child)
        if node is not tree.root or node.is_leaf():
            branches.append(indicator)
        return indicator

    visit(tree.root)
    clades = np.array(branches)
    branch_scores = odds @ clades.T
    eligible = np.maximum(0, branch_scores.max(axis=1))
    confidence = expit((eligible - 5.0) / 1.3)
    prior = np.where(clades.sum(axis=1) == 1, 0.6, 1.0)
    mass = prior.copy()
    for _ in range(3):
        allocations = confidence[:, None] * softmax(branch_scores + np.log(mass), axis=1)
        mass = prior + allocations.sum(axis=0)
    # Remove each site's own assignment before using the learned branch rates.
    branch_mass = mass - allocations
    branch_prior = np.log(branch_mass / branch_mass.sum(axis=1, keepdims=True))
    mut_prior = np.interp(background[:, 0], [0.02, 0.08, 0.145, 0.17, 0.27],
                          [3.5, 3.2, 2.0, -2.0, -4.0])
    scores = branch_scores + branch_prior + mut_prior[:, None]
    best = np.argmax(scores, axis=1)
    row = np.arange(len(best))
    present = (scores[row, best] > 0) & (branch_scores[row, best] > 1.5)
    return np.where(present[:, None], clades[best], 0)


def _pipeline(ref, alt, threads):
    model = ReadLikelihood(ref, alt)
    model.fit(initialize=True)
    all_cells = np.arange(ref.shape[1])
    engine_calls = 0

    def infer(cells, initial=None):
        nonlocal engine_calls
        engine_calls += 1
        odds = model.log_odds()[:, cells]
        # Mapping artifacts receive a fitted site background in the read
        # model. Only suppress a site during tree search if even independent
        # mutation assignments cannot establish significant evidence.
        high_background = model.background[:, 0] > 0.075
        weak = np.maximum(0, odds).sum(axis=1) < np.log1p(len(cells)) + 1.5
        probs = expit(-np.where((high_background & weak)[:, None], 0, odds))
        engine = CltEngine(threads=threads, reroot=True)
        nwk, calls, score = engine.infer_matrix(probs, init_nwk=initial)
        return nwk, _filter_artifacts(calls, odds, model.background), score

    nwk, calls, _ = infer(all_cells)
    model.fit(calls, rounds=5, fit_balance=True)
    nwk, calls, score = infer(all_cells, nwk)

    detected = {}
    singlets = all_cells
    for _ in range(4):
        new = score_doublets(model, calls, singlets, detect=True, contaminated=len(detected) >= 2)
        if not new:
            break
        detected.update(new)
        remaining = np.array([c for c in singlets if c not in new], dtype=int)
        to_index = {c: str(i) for i, c in enumerate(remaining, 1)}
        warm = _label_newick(nwk, [to_index.get(c) for c in singlets], prune=True)
        singlets = remaining
        include = np.isin(all_cells, singlets)
        model.fit(calls, include=include, rounds=5, fit_balance=True)
        nwk, calls[:, singlets], score = infer(singlets, warm)
    odds = model.log_odds()
    calls[:, singlets] = _place_mutations(nwk, odds[:, singlets], model.background)
    if detected:
        parents = score_doublets(model, calls, singlets, detect=False)
        for c in detected:
            a, b = parents.get(c, tuple(singlets[:2]))
            detected[c] = a, b
            calls[:, c] = np.maximum(calls[:, a], calls[:, b])
    return nwk, calls, score, detected, singlets, engine_calls


def run_pipeline(input_npz, output_dir, threads=1, seed=0):
    """Infer a rooted singlet phylogeny and joint somatic genotype matrix."""
    # All optimizations use fixed starts and deterministic tie ordering.
    with np.load(input_npz, allow_pickle=False) as data:
        ref, alt = data["ref_counts"], data["alt_counts"]
        cell_names = data["cell_names"].astype(str).tolist()
        site_names = data["site_names"].astype(str).tolist()
    if (ref.shape != alt.shape or ref.shape != (len(site_names), len(cell_names))
            or not ref.size or not np.issubdtype(ref.dtype, np.integer)
            or not np.issubdtype(alt.dtype, np.integer) or np.any(ref < 0) or np.any(alt < 0)
            or len(set(cell_names)) != len(cell_names) or len(set(site_names)) != len(site_names)):
        raise ValueError("Expected nonempty aligned read counts and unique cell and site names")
    if threads < 1:
        raise ValueError("--threads must be positive")

    blas = threadpool_limits(limits=threads, user_api="blas") if threadpool_limits else nullcontext()
    with blas:
        nwk, calls, score, detected, singlets, invocations = _pipeline(ref, alt, threads)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "tree.nwk").write_text(
        _label_newick(nwk, [cell_names[c] for c in singlets]) + "\n", encoding="utf-8"
    )
    np.save(output / "genotypes.npy", calls)
    metadata = {
        "doublets": [{"cell": cell_names[c], "parent1": cell_names[a], "parent2": cell_names[b]}
                     for c, (a, b) in sorted(detected.items())],
        "singlet_log_likelihood": score,
        "engine_invocations": invocations,
    }
    (output / "doublets.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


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
