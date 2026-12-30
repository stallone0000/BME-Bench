"""Infer diploid dosage and donor events from the two captures."""
import numpy as np
from scipy import sparse
from scipy.special import softmax


DEPTH = np.repeat(np.arange(1, 5), np.arange(2, 6))
ALT = np.concatenate([np.arange(d + 1) for d in range(1, 5)])


def _likelihood(p, burst):
    a = ALT
    r = DEPTH - ALT
    likelihood = ((1 - burst) * p[..., None]**a * (1 - p[..., None])**r
                  + burst * (p[..., None] * (r == 0) + (1 - p[..., None]) * (a == 0)))
    return np.maximum(likelihood, 1e-12)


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
        self.pair = _likelihood(mixed, burst).transpose(0, 3, 1, 2).astype(np.float32)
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
        post = post.astype(np.float32, copy=False)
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
        post = post.astype(np.float32, copy=False)
        for orientation in range(self.orientations):
            first, second = ((self.first, self.second) if orientation == 0
                             else (self.second, self.first))
            for left in range(0, self.pairs, 64):
                right = min(left + 64, self.pairs)
                a, b = first[left:right], second[left:right]
                predict = np.einsum("plcg,plg->plc", major[b], post[a])
                np.log(predict, out=predict)
                log_predict = np.ascontiguousarray(predict.reshape(len(a), -1).T)
                start = self.k + orientation * self.pairs + left
                logs[:, start:start + len(a)] = (features @ log_predict) + self.d_prior
        return softmax(logs, axis=1)

    def evidence(self, features, weights, conditionals, pair_strength):
        shape = (self.loci, 14)
        singlets = features.T @ weights[:, :self.k].copy()
        result = np.einsum("lck,lcg->klg", singlets.reshape(*shape, self.k),
                           np.log(self.single))
        if not self.pairs or pair_strength == 0:
            return result
        major, minor = (np.log(x) for x in conditionals)
        for orientation in range(self.orientations):
            first, second = ((self.first, self.second) if orientation == 0
                             else (self.second, self.first))
            start = self.k + orientation * self.pairs
            responsibility = weights[:, start:start + self.pairs]
            row, pair = np.nonzero(responsibility > .003)
            active = sparse.csr_matrix((responsibility[row, pair], (pair, row)),
                                       shape=(self.pairs, features.shape[0]))
            tally = (active @ features).tocoo()
            locus, category = np.divmod(tally.col, 14)
            a, b = first[tally.row], second[tally.row]
            for donor, partner, conditional in ((a, b, major), (b, a, minor)):
                index = donor * self.loci + locus
                terms = conditional[partner, locus, category] * (tally.data * pair_strength)[:, None]
                for genotype in range(3):
                    result[:, :, genotype] += np.bincount(
                        index, weights=terms[:, genotype], minlength=self.k * self.loci
                    ).reshape(self.k, self.loci)
        return result


class Relatives:
    """A forest of supported identity-by-descent relationships."""

    def __init__(self, post, base, frequency):
        self.prior = np.exp(base)
        self.frequency = frequency
        k = len(post)
        dosage = post[..., 2] + .5 * post[..., 1]
        first, second = np.triu_indices(k, 1)
        a, b = dosage[first], dosage[second]
        shared_one = a * b / frequency + (1 - a) * (1 - b) / (1 - frequency)
        shared_two = np.einsum("plg,plg,lg->pl", post[first], post[second],
                               1 / self.prior)
        ratios = np.stack((np.ones_like(shared_one), shared_one, shared_two), axis=1)
        mixing = np.broadcast_to([.72, .24, .04], (len(first), 3)).copy()
        for _ in range(50):
            weighted = mixing[..., None] * ratios
            mixing = (weighted / weighted.sum(1, keepdims=True)).mean(2)
        support = np.log((mixing[..., None] * ratios).sum(1)).sum(1)
        parent = np.arange(k)
        adjacency = [[] for _ in range(k)]

        def root(donor):
            while parent[donor] != donor:
                donor = parent[donor]
            return donor

        for edge in np.argsort(-support, kind="stable"):
            if support[edge] < 11:
                break
            a, b = first[edge], second[edge]
            p, q = root(a), root(b)
            if p != q:
                parent[p] = q
                adjacency[a].append((b, mixing[edge]))
                adjacency[b].append((a, mixing[edge]))
        self.edges = []
        visited = set()

        def visit(donor):
            visited.add(donor)
            for neighbor, mixture in adjacency[donor]:
                if neighbor not in visited:
                    self.edges.append((donor, neighbor, mixture))
                    visit(neighbor)

        for donor in range(k):
            if donor not in visited:
                visit(donor)

    def _message(self, state, mixture):
        post = softmax(state, axis=-1)
        dosage = post[:, 2] + .5 * post[:, 1]
        ref = (1 - dosage) / (1 - self.frequency)
        alt = dosage / self.frequency
        shared = np.stack((ref, (ref + alt) * .5, alt), axis=-1)
        return np.log(mixture[0] + mixture[1] * shared + mixture[2] * post / self.prior)

    def posterior(self, state):
        if not self.edges:
            return softmax(state, axis=-1)
        state = state.copy()
        upward = []
        for parent, child, mixture in reversed(self.edges):
            message = self._message(state[child], mixture)
            state[parent] += message
            upward.append(message)
        for (parent, child, mixture), message in zip(self.edges, reversed(upward)):
            state[child] += self._message(state[parent] - message, mixture)
        return softmax(state, axis=-1)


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

    relatives = None
    for iteration in range(6):
        conditional = assay.conditionals(post)
        assignment = assay.assignments(post, assay.features, conditional)
        evidence = assay.evidence(assay.features, assignment, conditional,
                                  0. if iteration == 0 else .85)
        if iteration == 2:
            independent = softmax(discovery + evidence, axis=-1)
            relatives = Relatives(independent, base, frequency)
        updated = (softmax(discovery + evidence, axis=-1) if relatives is None
                   else relatives.posterior(discovery + evidence))
        post = .15 * post + .85 * updated

    # Out-of-fold predictions prevent a droplet's reads from sharpening the
    # genotype posterior used to score that same droplet.
    conditional = assay.conditionals(post)
    assignment = assay.assignments(post, assay.features, conditional)
    evidence = assay.evidence(assay.features, assignment, conditional, .9)
    dosage_post = relatives.posterior(discovery + evidence)
    probability = np.empty((len(alt), k + assay.pairs), dtype=np.float64)
    fold_count = min(8, len(alt))
    order = np.random.default_rng(127).permutation(len(alt))
    for fold in range(fold_count):
        selected = order[fold::fold_count]
        features = assay.features[selected]
        held_out = assay.evidence(features, assignment[selected], conditional, .9)
        trained = relatives.posterior(discovery + evidence - held_out)
        prediction = assay.assignments(trained, features, assay.conditionals(trained))
        probability[selected, :k] = prediction[:, :k]
        probability[selected, k:] = prediction[:, k:k + assay.pairs]
        if assay.orientations == 2:
            probability[selected, k:] += prediction[:, k + assay.pairs:]
    # A moderate correction favors the better identified singlet class on
    # droplets whose held-out genotypes leave the class undecided.
    probability[:, :k] *= np.exp(.35)
    probability /= probability.sum(1, keepdims=True)
    return dosage_post @ np.array([0., .5, 1.]), probability
