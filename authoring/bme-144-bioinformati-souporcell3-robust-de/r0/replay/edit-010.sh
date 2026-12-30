cat > cluster.py <<'PY'
"""Discover diploid donor profiles from sparse allele counts."""
import numpy as np
from scipy import sparse
from scipy.cluster.vq import kmeans2
from scipy.special import expit, softmax


DEPTH = np.repeat(np.arange(1, 5), np.arange(2, 6))
ALT = np.concatenate([np.arange(d + 1) for d in range(1, 5)])


def observations(alt, ref):
    """Pack observed REF fractions, ascending locus indices and validity masks."""
    cell, locus = np.nonzero(alt + ref)
    size = np.bincount(cell, minlength=len(alt))
    shape = (len(alt), int(size.max(initial=0)))
    cell_data = np.zeros(shape)
    cell_loci = np.zeros(shape, dtype=int)
    weights = np.zeros(shape)
    index = np.arange(len(cell)) - (np.cumsum(size) - size)[cell]
    ref_c, alt_c = ref[cell, locus], alt[cell, locus]
    cell_data[cell, index] = ref_c / (ref_c + alt_c)
    cell_loci[cell, index] = locus
    weights[cell, index] = 1
    return cell_data, cell_loci, weights


class Discovery:
    def __init__(self, alt, ref, freq, het, ambient, rho):
        self.alt = sparse.csr_matrix(alt, dtype=np.float32)
        self.ref = sparse.csr_matrix(ref, dtype=np.float32)
        self.n, self.loci = alt.shape
        depth = alt + ref
        self.size = depth.sum(1)
        frequency = np.clip(freq, 1e-5, 1 - 1e-5)
        self.log_prior = np.log(np.array([
            (1 - frequency)**2, 2 * frequency * (1 - frequency), frequency**2
        ]).T)
        self.p = .009 + .982 * ((1 - rho) * np.stack([
            np.zeros_like(het), het, np.ones_like(het)
        ], axis=-1) + rho * ambient[:, None])
        self.log_p = np.log(self.p)
        self.log_q = np.log1p(-self.p)
        a = ALT[None, None, :]
        r = (DEPTH - ALT)[None, None, :]
        p = self.p[:, :, None]
        self.likelihood = p**a * (1 - p)**r
        background = np.einsum("lg,lgc->lc", np.exp(self.log_prior), self.likelihood)
        self.relative = self.likelihood / background[:, None, :]
        row, locus = np.nonzero(depth)
        d = depth[row, locus].astype(int)
        category = d * (d + 1) // 2 - 1 + alt[row, locus]
        self.features = sparse.csr_matrix(
            (np.ones(len(row), np.float32), (row, 14 * locus + category)),
            shape=(len(alt), 14 * self.loci)
        )
        self.by_locus = self.features.tocsc()

    def evidence(self, weights):
        return self.alt.T @ weights, self.ref.T @ weights

    def posterior(self, weights, strength=1.0):
        a, r = self.evidence(weights.astype(np.float32))
        return softmax(self.log_prior[:, :, None] + strength * (
            a[:, None, :] * self.log_p[:, :, None] + r[:, None, :] * self.log_q[:, :, None]
        ), axis=1)

    def scores(self, post):
        relative = np.einsum("lgk,lgc->lck", post, self.relative)
        return self.features @ np.log(relative).reshape(14 * self.loci, -1).astype(np.float32)

    def graph(self, k):
        prior = np.exp(self.log_prior)
        ratio = np.einsum("lgc,lg,lgd->lcd", self.relative, prior, self.relative)
        local = np.log(ratio).astype(np.float32)
        similarity = np.zeros((self.n, self.n), dtype=np.float32)
        for locus in range(self.loci):
            offsets = self.by_locus.indptr[14 * locus:14 * (locus + 1) + 1]
            rows = self.by_locus.indices[offsets[0]:offsets[-1]]
            categories = np.repeat(np.arange(14), np.diff(offsets))
            similarity[rows[:, None], rows] += local[locus, categories[:, None], categories]
        np.fill_diagonal(similarity, -np.inf)
        # An edge estimates the chance of sharing a donor. Capping this at one
        # prevents a few unusually deep droplets from dominating the embedding.
        affinity = expit(similarity - np.log(max(2, k - 1))).astype(np.float32)
        affinity[similarity < 0] = 0
        return similarity, affinity

    def doublet_scores(self, post):
        k = post.shape[2]
        first, second = np.triu_indices(k, 1)
        p = (self.p[:, :, None] + self.p[:, None, :]) * .5
        a = ALT[None, None, None, :]
        r = (DEPTH - ALT)[None, None, None, :]
        likelihood = p[..., None]**a * (1 - p[..., None])**r
        background = np.einsum("lg,lgc->lc", np.exp(self.log_prior), self.likelihood)
        pair = np.einsum("lgp,lhp,lghc->lcp", post[:, :, first], post[:, :, second],
                         likelihood, optimize=False)
        return self.features @ np.log(pair / background[:, :, None]).reshape(
            14 * self.loci, -1
        ).astype(np.float32)

    def refine(self, weights, iterations, quality=None):
        if quality is None:
            quality = np.ones(self.n, np.float32)
        for step in range(iterations):
            post = self.posterior(weights * quality[:, None], .85)
            score = self.scores(post)
            # Small groups can otherwise be lost to the likelihood of the
            # larger groups before their own genotype estimates settle.
            temp = max(1., 2.5 - step * .25)
            weights = softmax(score / temp, axis=1)
        return weights


def _projection(assay, start, reliability, lock):
    profiles = start.copy()
    for step in range(3):
        scores = (assay.alt @ np.log(profiles).T
                  + assay.ref @ np.log1p(-profiles).T)
        if step < 2:
            scale = np.maximum(1, assay.size / (.5 * 2**step))
        else:
            scale = np.ones(assay.n)
        weights = softmax(scores * (27 / scale[:, None]), axis=1)
        a, r = assay.evidence((weights * reliability[:, None]).astype(np.float32))
        empirical = np.clip((a.T + 1) / (a.T + r.T + 2), .01, .99)
        profiles = np.where(lock[:, None], start, empirical)
    return scores, weights


def _locks(assay, start, reliability, expected, k):
    lock = np.zeros(k, dtype=bool)
    scores, _ = _projection(assay, start, reliability, lock)
    sizes = np.maximum(expected.sum(0), 1e-6)
    for _ in range(k // 2):
        winner = scores.argmax(1)
        support = expected[np.arange(assay.n), winner]
        retention = np.bincount(winner, weights=support, minlength=k) / sizes
        vulnerable = np.argsort(np.where(lock, np.inf, retention))[:min(4, k - lock.sum())]
        current = (np.minimum(retention, .98)**2).mean()
        best = current
        choice = None
        for group in vulnerable:
            trial = lock.copy()
            trial[group] = True
            trial_scores, _ = _projection(assay, start, reliability, trial)
            pred = trial_scores.argmax(1)
            retained = np.bincount(pred, weights=expected[np.arange(assay.n), pred],
                                   minlength=k) / sizes
            value = (np.minimum(retained, .98)**2).mean()
            if value > best + .00005:
                best, choice, next_scores = value, group, trial_scores
        if choice is None:
            break
        lock[choice] = True
        scores = next_scores
    return lock


def initialize(alt, ref, k, freq, het, ambient, rho, rate):
    assay = Discovery(alt, ref, freq, het, ambient, rho)
    if k == 1:
        post = assay.posterior(np.ones((len(alt), 1)))
        return (post * assay.p[:, :, None]).sum(1).T, np.ones(len(alt)), np.zeros(k, bool)

    rng = np.random.default_rng(7213)
    _, affinity = assay.graph(k)
    degree = affinity.sum(1)
    scale = 1 / np.sqrt(np.maximum(degree, np.median(degree) * .25 + .01))
    affinity *= scale[:, None]
    affinity *= scale[None, :]
    # A subspace iteration finds the leading eigenvectors of the normalized
    # graph without a full dense eigendecomposition.
    width = min(len(alt), 2 * k + 12)
    basis = rng.standard_normal((len(alt), width), dtype=np.float32)
    for _ in range(13):
        basis, _ = np.linalg.qr(affinity @ basis + .12 * basis)
    values, vectors = np.linalg.eigh(basis.T @ (affinity @ basis))
    embedding = basis @ vectors[:, -min(k, len(alt)):]
    embedding /= np.maximum(np.linalg.norm(embedding, axis=1, keepdims=True), 1e-6)

    best_value = -np.inf
    for _ in range(8):
        _, labels = kmeans2(embedding, min(k, len(alt)), iter=18, minit="++", rng=rng)
        weights = np.eye(k, dtype=np.float32)[labels]
        weights = assay.refine(weights, 12)
        post = assay.posterior(weights, .85)
        score = assay.scores(post)
        top = score.max(1)
        support = np.bincount(score.argmax(1), minlength=k)
        value = top.sum() - 25. * np.maximum(0, 8 - support).sum()
        if value > best_value:
            best_value, best_weights = value, weights

    weights = best_weights
    quality = np.ones(len(alt), np.float32)
    for _ in range(5):
        post = assay.posterior(weights * quality[:, None], .85)
        score = assay.scores(post)
        weights = softmax(score, axis=1)
        if rate > 0:
            pair = assay.doublet_scores(post)
            single_log = np.logaddexp.reduce(score, axis=1) + np.log(max(1-rate, 1e-6)/k)
            pair_log = np.logaddexp.reduce(pair, axis=1) + np.log(rate / pair.shape[1])
            quality = expit(single_log - pair_log).astype(np.float32)
    # Final probabilities use the diploid model as a prior on the empirical
    # profiles. Slight shrinkage keeps locked and updated profiles comparable.
    post = assay.posterior(weights * quality[:, None], .9)
    start = (post * assay.p[:, :, None]).sum(1).T
    a, r = assay.evidence((weights * quality[:, None]).astype(np.float32))
    depth = (a + r).T
    start = (start * (depth + 2.5) + .6) / (depth + 3.7)
    reliability = quality**2 * weights.max(1)**.5
    expected = weights * quality[:, None]
    lock = _locks(assay, start, reliability, expected, k)
    return np.clip(start, .001, .999), np.clip(reliability, 0, 1), lock
PY
