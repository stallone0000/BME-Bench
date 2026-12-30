"""Fit a clonal tree and separate single-cell profiles from droplet mixtures."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from scipy.special import expit

from .read_model import ReadModel


ENGINE = Path(__file__).resolve().parent.parent / "src" / "clt_engine"


def fit_tree(odds, threads, warm=None, restart=False):
    """Use local leaf indices in the native search and its warm start."""
    with TemporaryDirectory(prefix="clt-") as directory:
        path = Path(directory) / "matrix.txt"
        np.savetxt(path, expit(-odds), fmt="%.9g", header="HAPLOID", comments="")
        base_args = [str(ENGINE), "-v", "-r", "-u", "-T", str(threads)]

        def run(initial=None):
            args = base_args if initial is None else [*base_args, "-i", str(initial)]
            proc = subprocess.run([*args, str(path)], text=True, capture_output=True, check=True)
            fields = dict(line.split(": ", 1) for line in proc.stdout.splitlines() if ": " in line)
            return (float(fields["Maximum log-likelihood"]),
                    fields["Constructed single cell phylogeny"].rstrip(";"))

        if warm is None:
            return run()[1]
        initial = Path(directory) / "initial.nwk"
        initial.write_text(warm + ";\n", encoding="utf-8")
        best = run(initial)
        if restart:
            alternative = run()
            if alternative[0] > best[0] + 0.001:
                best = alternative
        return best[1]


def topology(newick):
    """Parse the native engine's unadorned binary tree over numeric indices."""
    stack = [[]]
    leaves = []
    integers = ""
    for ch in newick + ";":
        if ch.isdigit():
            integers += ch
            continue
        if integers:
            leaf = int(integers) - 1
            stack[-1].append(leaf)
            leaves.append(leaf)
            integers = ""
        if ch == "(":
            stack.append([])
        elif ch == ")":
            children = tuple(stack.pop())
            stack[-1].append(children)
    return stack[0][0], len(leaves)


def format_tree(tree, names):
    if isinstance(tree, int):
        return str(names[tree])
    a, b = tree
    return "(" + format_tree(a, names) + "," + format_tree(b, names) + ")"


def restrict_tree(tree, index):
    if isinstance(tree, int):
        return index.get(tree)
    a, b = (restrict_tree(child, index) for child in tree)
    if a is None:
        return b
    if b is None:
        return a
    return a, b


def clades_and_lca(tree, n):
    membership = []
    lca = np.zeros((n, n), dtype=int)

    def visit(node):
        if isinstance(node, int):
            tips = [node]
            lca[node, node] = len(membership)
        else:
            left, right = map(visit, node)
            lca[np.ix_(left, right)] = lca[np.ix_(right, left)] = len(membership)
            tips = left + right
        mask = np.zeros(n)
        mask[tips] = 1
        membership.append(mask)
        return tips

    visit(tree)
    return np.asarray(membership), lca


def place_mutations(odds, branches, error, extra_evidence=None, profiled=None):
    # Learn a mild branch prior from markers with unambiguous placements.
    evidence = np.clip(odds, -6, 16) @ branches.T
    if profiled is not None:
        evidence = 0.65 * profiled + 0.35 * evidence
    if extra_evidence is not None:
        evidence += extra_evidence
    size = branches.sum(axis=1)
    penalty = np.where(size == 1, 2.8, 2.0) + 13 * error
    preliminary = evidence - penalty
    winner = preliminary.argmax(axis=1)
    best = preliminary[np.arange(len(winner)), winner]
    second = np.partition(preliminary, -2, axis=1)[:, -2]
    unambiguous = np.clip((best - np.maximum(second, 0)) / 3, 0, 1)
    supported_branches = np.bincount(winner, weights=unambiguous, minlength=len(size))
    prior = np.log1p(0.55 * supported_branches)
    prior[-1] -= 1.5  # the biological model introduces mutations below the root
    scores = preliminary + prior
    winner = scores.argmax(axis=1)
    supported = ((scores[np.arange(len(winner)), winner] > 0)
                 & (evidence[np.arange(len(winner)), winner] > 0.5))
    calls = (branches[winner] * supported[:, None]).astype(np.int8)
    return calls, np.where(supported, winner, -1)


def calibration_weights(odds, branches, error):
    """Find markers that still support a cell's genotype without its own reads."""
    clipped = np.clip(odds, -6, 16)
    evidence = clipped @ branches.T
    size = branches.sum(axis=1)
    adjustment = np.where(size == 1, 2.8, 2.0) + 13 * error
    evidence -= adjustment
    weights = np.zeros(clipped.shape)
    for cell, membership in enumerate(branches.T):
        belongs = membership.astype(bool)
        if belongs.all():
            continue
        present = evidence[:, belongs].max(axis=1) - clipped[:, cell]
        absent = np.maximum(0, evidence[:, ~belongs].max(axis=1))
        support = present - absent
        weights[:, cell] = np.clip(support / 1.2, 0, 1)
    return weights


def ancestor_genotypes(branches, placement):
    genotypes = np.zeros((len(placement), len(branches)))
    supported = placement >= 0
    # A marker predates an ancestor if its clade contains that ancestor.
    genotypes[supported] = (branches[placement[supported]] @ branches.T
                            >= branches.sum(axis=1)[None, :] - 0.5)
    return genotypes


def decompose(g, branches, lca, placement, singlet_odds, doublet_odds,
              parents, queries, model):
    """Score all possible parent pairs using dosage at their shared ancestor."""
    dosage1, dosage2 = (np.clip(x, -7, 22) for x in doublet_odds)
    singlet_odds = np.clip(singlet_odds, -7, 22)
    columns = g.astype(float)
    pairs = np.triu_indices(len(parents), 1)
    shared_node = lca[pairs]
    part = columns.T @ dosage1
    overlap = ancestor_genotypes(branches, placement).T @ (dosage2 - 2 * dosage1)
    single = columns.T @ singlet_odds
    index = {cell: i for i, cell in enumerate(parents)}
    result = {}
    frequencies = g.sum(axis=1)
    for cell in queries:
        score = part[pairs[0], cell] + part[pairs[1], cell] + overlap[shared_node, cell]
        own = index.get(cell)
        if own is not None:
            score[(pairs[0] == own) | (pairs[1] == own)] = -np.inf
        if len(score) == 0 or not np.isfinite(score).any():
            continue
        if own is None:
            best_single = single[:, cell].max()
        else:
            candidates = single[:, cell].copy()
            candidates[own] = -np.inf
            # A droplet can create its own private marker calls during tree
            # fitting. Those calls cannot establish a competing lineage.
            private = (g[:, own] != 0) & (frequencies == 1)
            held_out = single[own, cell] - singlet_odds[private, cell].sum()
            best_single = max(candidates.max(), held_out - 8)
        ranked = np.argsort(-score, kind="stable")
        fraction = (model.alt[:, cell] - model.error[:, 0] * model.depth[:, cell]) / (
            np.maximum(1, model.depth[:, cell]) * (1 - 2 * model.error[:, 0]))
        balanced = (model.depth[:, cell] >= 4) & (fraction > 0.075) & (fraction < 0.94)
        flexible_null = None
        for choice in ranked[:100]:
            a, b = pairs[0][choice], pairs[1][choice]
            if not np.isfinite(score[choice]):
                break
            gain = score[choice] - best_single
            if gain < (9 if own is None else 13):
                break
            unique_a = (g[:, a] == 1) & (g[:, b] == 0)
            unique_b = (g[:, b] == 1) & (g[:, a] == 0)
            ea, eb = dosage1[unique_a, cell], dosage1[unique_b, cell]
            strength = min(np.clip(ea, -4, 9).sum(), np.clip(eb, -4, 9).sum())
            support_a, support_b = (ea > 1.5).sum(), (eb > 1.5).sum()
            if min(support_a, support_b) >= 2 and strength >= 4:
                result[cell] = (gain, parents[a], parents[b])
                break
            # For weak or purely dosage-based evidence, allow each competing
            # singlet to refit allele balance, dispersion and dropout first.
            prevalence_a = frequencies[unique_a & (dosage1[:, cell] > 1.5)]
            prevalence_b = frequencies[unique_b & (dosage1[:, cell] > 1.5)]
            weak_conflict = (min(support_a, support_b) >= 1 and max(support_a, support_b) >= 5
                             and strength >= 0 and gain >= 14
                             and min(prevalence_a.max(), prevalence_b.max()) >= 2)
            two = fraction[balanced & (g[:, a] == 1) & (g[:, b] == 1)]
            one = fraction[balanced & (unique_a | unique_b)]
            two_doses = False
            if min(len(one), len(two)) >= 7:
                difference = two.mean() - one.mean()
                deviation = np.sqrt(one.var() / len(one) + two.var() / len(two))
                two_doses = difference >= max(0.09, 2.15 * deviation)
            only_one_copy = len(two) < 3 and len(one) >= 22 and gain >= 16
            if not (weak_conflict or two_doses or only_one_copy):
                continue
            if flexible_null is None:
                best_profiles = np.argsort(-single[:, cell], kind="stable")[:4]
                # Optimize unique profiles once, including the candidate's
                # own genotype when it is still represented by a singlet.
                profiles = np.unique(g[:, best_profiles].T, axis=0)
                flexible_null = max(best_single, *(model.fitted_singlet_score(cell, h)
                                                    for h in profiles))
            gain = score[choice] - flexible_null
            if gain < (8 if weak_conflict else 12):
                continue
            result[cell] = (gain, parents[a], parents[b])
            break
    return result


def reconstruct(ref, alt, names, threads):
    n = ref.shape[1]
    if n < 2:
        raise ValueError("At least two barcodes are required for a binary lineage atlas")
    model = ReadModel(ref, alt)
    all_cells = np.arange(n)
    keep = np.ones(n, dtype=bool)
    tree, g, branches, lca, _ = infer_singlets(model, keep, threads)
    weight = calibration_weights(model.odds(), branches, model.error)
    model.calibrate(g, keep, rounds=2, mutant_weights=weight)
    odds = model.odds()
    g, placement = place_mutations(odds, branches, model.error)
    dosages = model.doublet_odds() if n >= 4 else (odds, odds)
    mixtures = decompose(g, branches, lca, placement, odds, dosages, all_cells, all_cells, model)
    # Drop the strongest candidates first so their inferred profiles cannot
    # supply parental support for weaker candidates.
    limit = min(n - 2, int(0.18 * n + 0.5))
    excluded = sorted(mixtures, key=lambda c: (-mixtures[c][0], c))[:limit]
    keep[excluded] = False
    old_tree = tree

    for stage in range(2):
        tree, g, branches, lca, _ = infer_singlets(model, keep, threads, old_tree,
                                                   restart=stage == 0 and bool(excluded))
        padded = np.zeros(ref.shape, dtype=np.int8)
        padded[:, keep] = g
        weight = np.zeros(ref.shape)
        weight[:, keep] = calibration_weights(model.odds()[:, keep], branches, model.error)
        model.calibrate(padded, keep, rounds=1, mutant_weights=weight)
        odds = model.odds()
        g, placement = place_mutations(odds[:, keep], branches, model.error)
        dosages = model.doublet_odds() if n >= 4 else (odds, odds)
        stable = decompose(g, branches, lca, placement, odds, dosages, all_cells[keep], all_cells, model)
        selected = sorted(stable, key=lambda c: (-stable[c][0], c))[:limit]
        if set(selected) == set(excluded):
            break
        excluded = selected
        keep[:] = True
        keep[excluded] = False
    else:
        tree, _, branches, lca, _ = infer_singlets(model, keep, threads, old_tree)

    profile = model.profile_sites(keep, branches)
    singlet_odds = model.odds()[:, keep]
    g, placement = place_mutations(singlet_odds, branches, model.error, profiled=profile)
    parents = all_cells[keep]
    calls = np.zeros(ref.shape, dtype=np.int8)
    calls[:, keep] = g
    doublets = []
    if len(excluded):
        pairs = np.triu_indices(len(parents), 1)
        dosage1, dosage2 = (np.clip(x[:, excluded], -7, 22) for x in dosages)
        linear = g.astype(float).T @ dosage1
        shared = ancestor_genotypes(branches, placement).T @ (dosage2 - 2 * dosage1)
        assignments = []
        for j in range(len(excluded)):
            score = linear[pairs[0], j] + linear[pairs[1], j] + shared[lca[pairs], j]
            best = score.argmax()
            assignments.append((pairs[0][best], pairs[1][best]))
        extra = np.zeros(profile.shape)
        for j, (a, b) in enumerate(assignments):
            copies = branches[:, a] + branches[:, b]
            extra[:, copies == 1] += dosage1[:, j, None]
            extra[:, copies == 2] += dosage2[:, j, None]
        g, _ = place_mutations(singlet_odds, branches, model.error,
                               extra_evidence=0.58 * extra, profiled=profile)
        calls[:, keep] = g
        for cell, (a, b) in zip(excluded, assignments):
            a, b = parents[a], parents[b]
            calls[:, cell] = calls[:, a] | calls[:, b]
            doublets.append({"cell": names[cell], "parent1": names[a], "parent2": names[b]})
    output_tree = format_tree(tree, np.asarray(names)[keep]) + ";"
    return output_tree, calls, doublets


def infer_singlets(model, keep, threads, old_tree=None, restart=False):
    odds = model.odds()[:, keep]
    search_odds = np.clip(odds, -6, 11.5)
    warm = None
    if old_tree is not None:
        index = {cell: i for i, cell in enumerate(np.flatnonzero(keep))}
        warm = format_tree(restrict_tree(old_tree, index), np.arange(1, 1 + keep.sum()))
    tree, n = topology(fit_tree(search_odds, threads, warm, restart))
    branches, lca = clades_and_lca(tree, n)
    g, placement = place_mutations(odds, branches, model.error)
    return tree, g, branches, lca, placement
