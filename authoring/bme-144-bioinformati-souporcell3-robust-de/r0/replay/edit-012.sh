cat > consensus.py <<'PY'
"""Infer diploid dosage and donor events from the two captures."""
import numpy as np
from scipy import sparse
from scipy.special import softmax


DEPTH = np.repeat(np.arange(1, 5), np.arange(2, 6))
ALT = np.concatenate([np.arange(d + 1) for d in range(1, 5)])


def _likelihood(p, burst):
    a = ALT
    r = DEPTH - ALT
    return ((1 - burst) * p[..., None]**a * (1 - p[..., None])**r
            + burst * (p[..., None] * (r == 0) + (1 - p[..., None]) * (a == 0)))


class Readout:
    def __init__(self, alt, ref, k, het, ambient, rho, burst, minor, prior):
        self.k = k
        self.loci = alt.shape[1]
        depth = alt + ref
        row, locus = np.nonzero(depth)
        d = depth[row, locus].astype(int)
        category = d * (d + 1) // 2 - 1 + alt[row, locus]
        self.features = sparse.csr_matrix(
            (np.ones(len(row), np.float32), (row, 14 * locus + category)),
            shape=(len(alt), 14 * self.loci)
        )
        fraction = np.stack([np.zeros_like(het), het, np.ones_like(het)], axis=1)
        self.p = .009 + .982 * ((1 - rho) * fraction + rho * ambient[:, None])
        read_rho = min(1., rho + .04)
        p = .009 + .982 * ((1 - read_rho) * fraction + read_rho * ambient[:, None])
        self.single = _likelihood(p, burst).transpose(0, 2, 1).copy()
        mixed = (1 - minor) * p[:, :, None] + minor * p[:, None, :]
        self.pair = _likelihood(mixed, burst).transpose(0, 3, 1, 2).copy()
        self.first, self.second = np.triu_indices(k, 1)
        self.pairs = len(self.first)
        self.orientations = 1 if minor == .5 else 2
        if self.pairs:
            prior = np.clip(prior, 1e-12, 1 - 1e-12)
            self.s_prior = np.log((1 - prior) / k)
            self.d_prior = np.log(prior / (self.orientations * self.pairs))
        else:
            self.s_prior = 0

    def conditionals(self, post):
        # The first tensor fixes the major genotype. The second fixes the
        # minor genotype. The other genotype is integrated out in each.
        major = np.einsum("lcfh,klh->klcf", self.pair, post)
        if self.orientations == 1:
            return major, major
        minor = np.einsum("lchf,klh->klcf", self.pair, post)
        return major, minor

    def assignments(self, post, features, conditionals):
        singles = np.einsum("lcg,klg->lck", self.single, post)
        logs = np.empty((features.shape[0], self.k + self.pairs * self.orientations),
                        dtype=np.float32)
        logs[:, :self.k] = (features @ np.log(singles).reshape(-1, self.k).astype(
            np.float32)) + self.s_prior
        major, _ = conditionals
        for orientation in range(self.orientations):
            first, second = ((self.first, self.second) if orientation == 0
                             else (self.second, self.first))
            for left in range(0, self.pairs, 64):
                right = min(left + 64, self.pairs)
                a, b = first[left:right], second[left:right]
                predict = np.einsum("plcg,plg->lcp", major[b], post[a])
                log_predict = np.log(predict).reshape(14 * self.loci, -1)
                start = self.k + orientation * self.pairs + left
                logs[:, start:start + len(a)] = (features @ log_predict.astype(
                    np.float32)) + self.d_prior
        return softmax(logs, axis=1)

    def evidence(self, features, weights, conditionals, pair_strength):
        shape = (self.loci, 14)
        singlets = features.T @ weights[:, :self.k].copy()
        result = np.einsum("lck,lcg->klg", singlets.reshape(*shape, self.k),
                           np.log(self.single))
        if not self.pairs or pair_strength == 0:
            return result
        major, minor = (np.log(x).astype(np.float32) for x in conditionals)
        for orientation in range(self.orientations):
            first, second = ((self.first, self.second) if orientation == 0
                             else (self.second, self.first))
            start = self.k + orientation * self.pairs
            tally = features.T @ weights[:, start:start + self.pairs].copy()
            tally = tally.T.reshape(self.pairs, *shape) * pair_strength
            for donor in range(self.k):
                keep = first == donor
                result[donor] += np.einsum("plc,plcg->lg", tally[keep], major[second[keep]])
                keep = second == donor
                result[donor] += np.einsum("plc,plcg->lg", tally[keep], minor[first[keep]])
        return result


def resolve(count, total, alt, ref, k, freq, het, ambient, rho, rate, burst, minor, prior):
    assay = Readout(alt, ref, k, het, ambient, rho, burst, minor, prior)
    frequency = np.clip(freq, 1e-7, 1 - 1e-7)
    base = np.log(np.stack([(1 - frequency)**2, 2 * frequency * (1 - frequency),
                            frequency**2], axis=-1))
    total = np.maximum(total, 0)
    a = np.clip(count, 0, total)[..., None]
    r = total[..., None] - a
    p = .985 * assay.p + .015 * (ambient[:, None] * .982 + .009)
    discovery = base + .85 * (a * np.log(p) + r * np.log1p(-p))
    post = softmax(discovery, axis=-1)

    for iteration in range(5):
        conditional = assay.conditionals(post)
        assignment = assay.assignments(post, assay.features, conditional)
        evidence = assay.evidence(assay.features, assignment, conditional,
                                  0. if iteration == 0 else .85)
        updated = softmax(discovery + evidence, axis=-1)
        post = .15 * post + .85 * updated

    # Out-of-fold predictions prevent a droplet's reads from sharpening the
    # genotype posterior used to score that same droplet.
    conditional = assay.conditionals(post)
    assignment = assay.assignments(post, assay.features, conditional)
    evidence = assay.evidence(assay.features, assignment, conditional, .9)
    dosage_post = softmax(discovery + evidence, axis=-1)
    probability = np.empty((len(alt), k + assay.pairs), dtype=np.float64)
    fold_count = min(8, len(alt))
    order = np.random.default_rng(127).permutation(len(alt))
    for fold in range(fold_count):
        selected = order[fold::fold_count]
        features = assay.features[selected]
        held_out = assay.evidence(features, assignment[selected], conditional, .9)
        trained = softmax(discovery + evidence - held_out, axis=-1)
        prediction = assay.assignments(trained, features, assay.conditionals(trained))
        probability[selected, :k] = prediction[:, :k]
        probability[selected, k:] = prediction[:, k:k + assay.pairs]
        if assay.orientations == 2:
            probability[selected, k:] += prediction[:, k + assay.pairs:]
    probability /= probability.sum(1, keepdims=True)
    return dosage_post @ np.array([0., .5, 1.]), probability
PY
