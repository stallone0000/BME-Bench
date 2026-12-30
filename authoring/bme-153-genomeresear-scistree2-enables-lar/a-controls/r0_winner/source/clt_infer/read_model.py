"""Read likelihoods for wild-type, heterozygous and mixed-cell barcodes."""

from math import comb

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import betaln, expit, logsumexp


def _binomial(ref, alt, fraction):
    return ref * np.log1p(-fraction) + alt * np.log(fraction)


def _beta_binomial(ref, alt, fraction, concentration):
    a = fraction * concentration
    b = (1.0 - fraction) * concentration
    # The binomial coefficient is common to all states at an observation.
    return betaln(alt + a, ref + b) - betaln(a, b)


class ReadLikelihood:
    """Empirical Bayes calibration with soft or tree-imputed genotype states."""

    concentrations = np.array([0.65, 0.95, 1.4, 2.1, 3.2, 5.0, 9.0, 18.0, 45.0, 150.0, 1000.0])

    def __init__(self, ref, alt):
        self.ref = np.asarray(ref, dtype=np.float64)
        self.alt = np.asarray(alt, dtype=np.float64)
        self.depth = self.ref + self.alt
        self.observed = self.depth > 0
        m, n = self.depth.shape
        self.background = np.full((m, 1), 0.012)
        self.dropout = np.full(n, 0.24)
        self.rho = np.full(n, 8.0)
        self.balance = np.full((m, n), 0.5)
        self.prevalence = np.full((m, 1), 0.15)
        self._het_grid = None

    def _components(self, background=None, hetero=None):
        e = self.background if background is None else background
        wild = _binomial(self.ref, self.alt, e)
        flipped = _binomial(self.alt, self.ref, e)
        low_error = _binomial(self.alt, self.ref, np.minimum(e, 0.025))
        alternate = np.logaddexp(flipped + np.log(0.80), low_error + np.log(0.20))
        if hetero is None:
            hetero = _beta_binomial(self.ref, self.alt, self.balance, self.rho)
        return wild, alternate, hetero

    def _mixture(self, wild, alternate, hetero):
        half_dropout = np.log(self.dropout / 2)
        log_het = np.log1p(-self.dropout)
        return logsumexp([wild + half_dropout, alternate + half_dropout, hetero + log_het], axis=0)

    def _initialize_background(self):
        best = np.full(len(self.background), -np.inf)
        hetero = _beta_binomial(self.ref, self.alt, self.balance, self.rho)
        coverage = self.observed.sum(axis=1, keepdims=True)
        for error in (0.004, 0.010, 0.020, 0.037, 0.062, 0.092, 0.125, 0.16, 0.20, 0.24, 0.28):
            wild, alternate, het = self._components(error, hetero)
            odds = self._mixture(wild, alternate, het) - wild
            p = np.full_like(self.prevalence, 0.15)
            for _ in range(7):
                posterior = expit(odds + np.log(p) - np.log1p(-p))
                p = ((posterior * self.observed).sum(axis=1, keepdims=True) + 0.25) / (coverage + 1.5)
            fit = (wild + np.logaddexp(np.log1p(-p), np.log(p) + odds)).sum(axis=1)
            fit -= 0.65 * np.log1p(error / 0.012)
            better = fit > best
            best[better] = fit[better]
            self.background[better, 0] = error
            self.prevalence[better] = p[better]

    def _update_concentration(self, weights):
        if self._het_grid is None:
            self._het_grid = np.stack([
                _beta_binomial(self.ref, self.alt, self.balance, rho)
                for rho in self.concentrations
            ])
        scores = np.einsum("ksc,sc->kc", self._het_grid, weights, optimize=False)
        prior_center = np.median(np.log(self.rho))
        scores -= 0.40 * (np.log(self.concentrations[:, None]) - prior_center) ** 2
        # Average neighboring concentrations to avoid jumping between grid points.
        posterior = np.exp(scores - logsumexp(scores, axis=0))
        self.rho = np.exp(np.log(self.concentrations) @ posterior)

    def fit(self, genotype=None, include=None, rounds=8, initialize=False, fit_balance=False):
        if initialize:
            self._initialize_background()
        if include is None:
            include = np.ones(self.depth.shape[1], dtype=bool)
        neighbors = self._lineage_neighbors(genotype, include) if fit_balance else None
        for iteration in range(rounds):
            wild, alternate, hetero = self._components()
            mutant = self._mixture(wild, alternate, hetero)
            if genotype is None:
                odds = mutant - wild + np.log(self.prevalence) - np.log1p(-self.prevalence)
                state = expit(odds)
            else:
                state = genotype
            alt_state = state * self.observed
            self.prevalence = ((alt_state[:, include].sum(axis=1, keepdims=True) + 0.25)
                               / (self.observed[:, include].sum(axis=1, keepdims=True) + 1.5))
            ref_dropout = alt_state * np.exp(wild + np.log(self.dropout / 2) - mutant)
            alt_dropout = alt_state * np.exp(alternate + np.log(self.dropout / 2) - mutant)
            retained = alt_state * np.exp(hetero + np.log1p(-self.dropout) - mutant)
            wt = self.observed * (1.0 - state) + ref_dropout
            # Reference observations and reference-only dropouts identify the
            # background. Downweight the flipped observations at noisy sites.
            flipped = alt_dropout * (0.35 + 0.45 * (self.background < 0.04))
            numerator = (wt[:, include] * self.alt[:, include]
                         + flipped[:, include] * self.ref[:, include]).sum(axis=1, keepdims=True)
            denominator = ((wt[:, include] + flipped[:, include]) * self.depth[:, include]
                           ).sum(axis=1, keepdims=True)
            background_prior = np.clip(np.median(self.background), 0.004, 0.025)
            self.background = np.clip((numerator + 22 * background_prior) / (denominator + 22),
                                      0.001, 0.30)
            dropout_prior = np.clip(np.median(self.dropout[include]), 0.10, 0.55)
            self.dropout = np.clip(((ref_dropout + alt_dropout).sum(axis=0) + 7 * dropout_prior)
                                   / (alt_state.sum(axis=0) + 7), 0.015, 0.90)
            if fit_balance and iteration in (1, 4):
                self._update_balance(retained, include, neighbors)
            self._update_concentration(retained)

    def _lineage_neighbors(self, genotype, include):
        if genotype is None or include.sum() < 4:
            return None
        profiles = genotype.T.astype(np.float32)
        donors = np.flatnonzero(include)
        dosage = profiles.sum(axis=1)
        distance = dosage[:, None] + dosage[donors] - 2 * (profiles @ profiles[donors].T)
        distance[donors, np.arange(len(donors))] = np.inf
        k = min(10, len(donors) - 1)
        nearest = np.argsort(distance, axis=1, kind="stable")[:, :k]
        neighbor_distance = np.take_along_axis(distance, nearest, axis=1)
        scale = np.maximum(neighbor_distance[:, :1], 3.0)
        weights = 1 / (1 + neighbor_distance / scale)
        row = np.repeat(np.arange(len(profiles)), k)
        return csr_matrix((weights.ravel(), (row, donors[nearest.ravel()])),
                          shape=(len(profiles), len(profiles)))

    def _update_balance(self, retained, include, neighbors):
        # Each well-covered observation contributes at most one unit of
        # information under WGA overdispersion.
        weight = retained * self.depth / (self.depth + 5.0)
        fraction = self.alt / np.maximum(self.depth, 1)
        centered = weight * (fraction - 0.5)
        by_cell = centered.sum(axis=0) / (weight.sum(axis=0) + 7)
        residual = centered - weight * by_cell
        by_site = residual[:, include].sum(axis=1, keepdims=True) / (
            weight[:, include].sum(axis=1, keepdims=True) + 14)
        mean = 0.5 + by_cell + by_site
        if neighbors is not None:
            # Borrow residual allelic imbalance across nearby singlets only.
            # A clonal imbalance can affect a subset of sites in those cells.
            local_residual = weight * (fraction - mean)
            local_weight = (neighbors @ weight.T).T
            mean += (neighbors @ local_residual.T).T / (local_weight + 2.0)
        self.balance = np.clip(mean, 0.20, 0.78)
        self._het_grid = None

    def likelihoods(self):
        wild, alternate, hetero = self._components()
        return wild, self._mixture(wild, alternate, hetero)

    def log_odds(self):
        wild, mutant = self.likelihoods()
        return np.where(self.observed, mutant - wild, 0.0)

    def doublet_odds(self, dropout, concentration):
        """Marginalize over the surviving reference and alternate chromosomes."""
        wild = _binomial(self.ref, self.alt, self.background)
        results = []
        for dosage in (1, 2):
            alt_copies, ref_copies = dosage, 4 - dosage
            terms = []
            for a in range(alt_copies + 1):
                for r in range(ref_copies + 1):
                    if a + r == 0:
                        continue
                    weight = (comb(alt_copies, a) * comb(ref_copies, r)
                              * (1 - dropout) ** (a + r) * dropout ** (4 - a - r))
                    if a == 0:
                        ll = wild
                    elif r == 0:
                        ll = _binomial(self.alt, self.ref, self.background)
                    else:
                        ll = _beta_binomial(self.ref, self.alt, a / (a + r), concentration)
                    terms.append(ll + np.log(weight / (1 - dropout ** 4)))
            results.append(np.where(self.observed, logsumexp(terms, axis=0) - wild, 0.0))
        return results
