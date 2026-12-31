"""Context reranking for linked molecular reports."""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

class GraphReranker:
    """Construct a small graph from reranked sentences and diffuse relevance scores."""

    def __init__(
        self,
        max_sentences: int = 128,
        similarity_threshold: float = 0.01,
        max_neighbors: int = 12,
        num_layers: int = 2,
        alpha: float = 0.6,
    ) -> None:
        self.max_sentences = max_sentences
        self.similarity_threshold = similarity_threshold
        self.max_neighbors = max_neighbors
        self.num_layers = max(1, num_layers)
        self.alpha = alpha

    def score(self, features):
        adjacency = self._build_adjacency(features)
        propagated = self._propagate(features, adjacency)
        return propagated @ features.T

    def _build_adjacency(self, features: NDArray[np.float32]) -> NDArray[np.float32]:
        if features.size == 0:
            return np.zeros((0, 0), dtype=np.float32)

        norms = np.linalg.norm(features, axis=1, keepdims=True) + 1e-8
        normalized = features / norms
        similarity = normalized @ normalized.T
        np.fill_diagonal(similarity, 0.0)

        if self.similarity_threshold > 0.0:
            similarity[similarity < self.similarity_threshold] = 0.0

        n = similarity.shape[0]
        if self.max_neighbors and self.max_neighbors < n:
            for i in range(n):
                row = similarity[i]
                if np.count_nonzero(row) <= self.max_neighbors:
                    continue
                keep_idx = np.argpartition(row, -self.max_neighbors)[-self.max_neighbors :]
                mask = np.ones_like(row, dtype=bool)
                mask[keep_idx] = False
                similarity[i][mask] = 0.0

        # Symmetrize to encourage mutual influence.
        similarity = np.maximum(similarity, similarity.T)
        np.fill_diagonal(similarity, 1.0)

        row_sum = similarity.sum(axis=1, keepdims=True)
        row_sum[row_sum == 0] = 1.0
        return similarity / row_sum

    def _propagate(self, features: NDArray[np.float32], adjacency: NDArray[np.float32]) -> NDArray[np.float32]:
        propagated = features.copy()
        base = features.copy()
        for _ in range(self.num_layers):
            propagated = adjacency @ propagated
            propagated = self.alpha * propagated + (1.0 - self.alpha) * base
            propagated = np.maximum(propagated, 0.0)
        return propagated

    def reconcile(self, case):
        """Return (link probabilities, released sentence IDs). See CONTRACT.md."""
        from itertools import permutations

        batches = len(case["panels"])
        size = np.asarray(case["depth"]).shape[1]
        if not batches:
            return np.empty((0, size, size)), np.empty((0, size, 2), dtype=int)

        orders = np.array(list(permutations(range(size))))
        blocks = np.arange(size)
        incidence = np.eye(size)[orders]
        dates = _date_scores(np.asarray(case["day"], dtype=float), orders)
        overlaps = _accession_overlap(np.asarray(case["affinity"]), size)
        overlaps = overlaps.reshape(batches, size, size).transpose(0, 2, 1)
        likelihood, prior = _identity_likelihood(case)
        probabilities = _chart_marginals(
            likelihood, prior, overlaps, dates, orders, incidence, blocks
        )

        releases = np.full((batches, size, 2), -1, dtype=int)
        for batch, genes in enumerate(case["panels"]):
            sentences = np.full((size, 2), -1, dtype=int)
            for gene_index, gene in enumerate(genes):
                for hit in case["candidates"].get(gene, ()):
                    if (hit["gene"] == gene and not hit["family"] and not hit["planned"]
                            and hit["call"] in ("POS", "VUS", "NEG")):
                        sentences[hit["row"], gene_index] = hit["id"]

            eligible = sentences >= 0
            link = probabilities[batch]
            unavailable = link @ (~eligible)
            # Penalize wrong provenance, with an extra cost if the true assay is NA.
            utility = (link[:, :, None] - 2.1 * (1 - link[:, :, None])
                       - .85 * unavailable[:, None, :])
            utility = np.where(eligible[None, :, :], utility, -1)
            scores = np.maximum(utility, 0).sum(axis=-1)
            assignment = orders[np.argmax(scores[blocks, orders].sum(axis=1))]
            releases[batch] = np.where(
                utility[blocks, assignment] > 0, sentences[assignment], -1
            )
        return probabilities.clip(0, 1), releases


def _propagated_overlap(overlap):
    """Reapply the default graph scorer to a candidate accession overlap matrix."""
    norms = np.sqrt(np.diag(overlap)) + np.float32(1e-8)
    inverse_norm = 1 / norms
    similarity = overlap * (inverse_norm[:, None] * inverse_norm)
    np.fill_diagonal(similarity, 0)
    similarity[similarity < .01] = 0
    if len(overlap) > 12:
        top = np.argpartition(similarity, -12, axis=1)[:, -12:]
        retained = np.zeros_like(similarity)
        np.put_along_axis(retained, top, np.take_along_axis(similarity, top, axis=1), axis=1)
        similarity = np.maximum(retained, retained.T)
    np.fill_diagonal(similarity, 1)
    adjacency = similarity / similarity.sum(axis=1, keepdims=True)
    first = .6 * (adjacency @ overlap) + .4 * overlap
    return .6 * (adjacency @ first) + .4 * overlap


def _accession_overlap(affinity, size):
    """Estimate shared accession fields by undoing graph diffusion."""
    affinity = np.asarray(affinity, dtype=np.float32)
    estimate = (affinity + affinity.T) * .5
    # Disjoint register fields give a diagonal Gram matrix. A score below
    # the undiffused contribution of three fields rules out a full set.
    register_scores = affinity.diagonal()[:size]
    register_counts = np.where(register_scores >= 1.2, 3, np.rint(register_scores))
    register = np.diag(register_counts)
    best_error = np.inf
    for _ in range(14):
        overlap = np.rint(estimate).clip(0, 3)
        overlap[:size, :size] = register
        counts = np.diag(overlap)
        overlap = np.minimum(overlap, np.minimum(counts[:, None], counts))
        residual = affinity - _propagated_overlap(overlap)
        error = np.sum(residual ** 2)
        if error < best_error:
            best_error, best = error, overlap
        if error < 1e-5:
            break
        estimate = (estimate + .85 * (residual + residual.T)).clip(-.35, 3.35)
    return best[size:, :size]


def _date_scores(days, orders):
    """Marginalize a batch-wide date offset and occasional noisy dates."""
    size = days.shape[1]
    residual = days[1:][:, orders] - days[0]
    observed = np.isfinite(residual)
    residual = np.where(observed, residual, 0)
    dates = days[np.isfinite(days)]
    outlier_scale = max(20, np.ptp(dates) * .38) if dates.size else 20

    # Each mask identifies the dates explained by the shared-offset model.
    masks = ((np.arange(2 ** size)[:, None] >> np.arange(size)) & 1).astype(float)
    count = np.einsum("bpi,mi->bpm", observed, masks)
    total = np.einsum("bpi,mi->bpm", residual, masks)
    squares = np.einsum("bpi,mi->bpm", residual ** 2, masks)
    mask_count = masks.sum(axis=1)
    mask_weight = .9 ** mask_count * .1 ** (size - mask_count)
    evidence = np.zeros_like(total)
    for sigma, weight in ((1.5, .35), (4.5, .4), (12., .2), (30., .05)):
        inlier_ratio = (outlier_scale / sigma) ** count
        for shift, shift_weight in ((3., .59), (15., .33), (60., .08)):
            ratio = (shift / sigma) ** 2
            adjusted = np.maximum(squares - total ** 2 / (count + 1 / ratio), 0)
            evidence += (weight * shift_weight * inlier_ratio
                         * np.exp(-.5 * adjusted / sigma ** 2) / np.sqrt(1 + count * ratio))
    return .84 * np.log(np.einsum("bpm,m->bp", evidence, mask_weight))


def _identity_likelihood(case):
    """Build likelihoods of the reads given a latent tumor allele fraction."""
    from scipy.special import betaln, softmax

    depth = np.asarray(case["depth"], dtype=float)
    alt = np.asarray(case["alt"], dtype=float)
    purity = np.asarray(case["purity"], dtype=float)
    fraction = np.array([0., .07, .15, .24, .34, .45, .56, .67, .77,
                         .86, .95, 1.04, 1.15, 1.29])
    weights = np.array([.40, .018, .022, .03, .04, .047, .05, .053, .063,
                        .072, .082, .065, .042, .016])
    weights /= weights.sum()
    signal = .5 * purity[:, :, None, None] * fraction
    concentration = 60 + 155 * np.exp(-signal / .035)

    def read_likelihood(error):
        rate = error + (1 - 2 * error) * signal
        a = concentration * rate
        b = concentration - a
        return betaln(alt[..., None] + a, (depth - alt)[..., None] + b) - betaln(a, b)

    initial = read_likelihood(.007)
    zero = softmax(initial + np.log(weights), axis=-1)[..., 0]
    weighted_alt = alt * zero
    weighted_depth = depth * zero
    batch_error = ((3.5 + weighted_alt.sum(axis=(1, 2), keepdims=True))
                   / (500 + weighted_depth.sum(axis=(1, 2), keepdims=True)))
    local_error = ((170 * batch_error + weighted_alt.sum(axis=1, keepdims=True))
                   / (170 + weighted_depth.sum(axis=1, keepdims=True)))
    likelihood = read_likelihood(local_error[..., None])
    likelihood -= likelihood.max(axis=-1, keepdims=True)
    likelihood *= .93
    # The unlabeled reads can tell whether a locus is usually absent or clonal.
    # Shrink the estimate toward the same broad prior at every locus.
    prior = weights
    for _ in range(4):
        memberships = softmax(likelihood + np.log(prior), axis=-1)
        prior = (18 * weights + memberships.sum(axis=(0, 1))) / (18 + depth.shape[0] * depth.shape[1])
    return likelihood, np.log(prior)


def _alias_scores(overlaps, reliability):
    """Mix independent field errors with report-level accession confusion."""
    size = overlaps.shape[1]
    if size == 1:
        return np.zeros_like(overlaps)
    odds = reliability * (size - 1) / (1 - reliability)
    support = odds ** overlaps
    # A mislabelled report can have several fields agreeing on another block.
    confused = (support.sum(axis=1, keepdims=True) - support) / (size - 1)
    return np.log(.94 * support + .06 * confused)


def _molecular_scores(log_template, read_prob):
    from scipy.special import softmax

    template = softmax(log_template, axis=-1)
    agreement = np.einsum("cslg,ilg->csil", template, read_prob)
    return np.log(np.maximum(agreement, 1e-250)).sum(axis=-1)


def _chart_marginals(likelihood, prior, overlaps, dates, orders, incidence, blocks):
    """Integrate one-to-one assignments using conditional permutation updates."""
    from scipy.special import logsumexp, softmax

    register = likelihood[0] + prior
    read_prob = np.exp(likelihood[1:])
    batch_count, size = overlaps.shape[:2]
    molecular = np.stack([
        _molecular_scores(register[None], reads)[0] for reads in read_prob
    ])
    base_scores = molecular[:, blocks, orders].sum(axis=-1) + dates
    if size > 1:
        # Estimate the field error rate from the marginal likelihood of the
        # observed accessions, integrating over uncertain report permutations.
        rates = np.linspace(1 / size, .96, 12)
        fields = overlaps.sum()
        alias_scores = np.stack([
            _alias_scores(overlaps, rate)[:, blocks, orders].sum(axis=-1)
            for rate in rates
        ])
        rate_prior = 10 * (.76 * np.log(rates) + .24 * np.log1p(-rates))
        rate_score = (
            logsumexp(base_scores + alias_scores, axis=-1).sum(axis=-1)
            + fields * np.log((1 - rates) / (size - 1)) + rate_prior
        )
        reliability = softmax(rate_score) @ rates
        context = _alias_scores(overlaps, reliability)[:, blocks, orders].sum(axis=-1) + dates
    else:
        context = dates
    initial = softmax(base_scores - dates + context, axis=-1)

    # Keep independent chains in a single array and average their exact
    # conditional marginals, rather than counting sampled links.
    def draw(probabilities):
        cumulative = probabilities.cumsum(axis=-1)
        sample = rng.random(cumulative.shape[:-1] + (1,))
        return (cumulative[..., :-1] < sample).sum(axis=-1)

    def likelihood_for(assignment):
        return likelihood[np.arange(1, batch_count + 1)[None, :, None], assignment]

    rng = np.random.default_rng(3179)
    chains = 3
    indices = draw(np.broadcast_to(initial, (chains,) + initial.shape))
    assignments = orders[indices]
    chosen = likelihood_for(assignments)
    total = chosen.sum(axis=1)
    posterior = np.zeros((batch_count, chains, len(orders)))
    flat_incidence = incidence.reshape(len(orders), -1)

    # Reassign all physical labels together to move between chart solutions
    # that differ only in which register blocks anchor the same report groups.
    order_index = {tuple(order): index for index, order in enumerate(orders)}
    relabel = np.array([[order_index[tuple(order[labels])] for labels in orders]
                        for order in orders])
    chain_index = np.arange(chains)
    label_posterior = np.zeros(overlaps.shape)
    label_updates = 0
    sweeps, burn_in = (28, 7) if batch_count > 1 else (1, 0)
    for sweep in range(sweeps):
        for batch in range(batch_count):
            cavity = total - chosen[:, batch]
            scores = _molecular_scores(cavity + register, read_prob[batch])
            conditional = softmax(
                scores[:, blocks, orders].sum(axis=-1) + context[batch], axis=-1
            )
            if sweep >= burn_in:
                posterior[batch] += conditional
            indices[:, batch] = draw(conditional)
            assignments[:, batch] = orders[indices[:, batch]]
            chosen[:, batch] = likelihood[batch + 1, assignments[:, batch]]
            total = cavity + chosen[:, batch]

        if batch_count > 1 and sweep % 2 == 0:
            anchor = logsumexp(register[None, :, None] + total[:, None], axis=-1).sum(axis=-1)
            relabel_indices = relabel[indices]
            chart_context = context[np.arange(batch_count)[None, :, None], relabel_indices].sum(axis=1)
            label_scores = anchor[:, blocks, orders].sum(axis=-1) + chart_context
            label_prob = softmax(label_scores, axis=-1)
            if sweep >= burn_in:
                mapping = (label_prob @ flat_incidence).reshape(chains, size, size)
                inverse = np.argsort(assignments, axis=-1)
                links = np.take_along_axis(mapping[:, None], inverse[:, :, None], axis=-1)
                label_posterior += links.mean(axis=0)
                label_updates += 1
            labels = draw(label_prob)
            indices = relabel_indices[chain_index[:, None], np.arange(batch_count), labels[:, None]]
            assignments = orders[indices]
            chosen = likelihood_for(assignments)
            total = chosen.sum(axis=1)

    marginals = posterior.mean(axis=1) / (sweeps - burn_in)
    links = (marginals @ flat_incidence).reshape(overlaps.shape)
    if label_updates:
        links = .65 * links + .35 * label_posterior / label_updates
    return links
