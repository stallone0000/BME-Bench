"""Count likelihoods with endpoint dropout and continuous amplification imbalance."""
from math import comb

import numpy as np
from scipy.optimize import minimize
from scipy.special import betainc, expit, logsumexp


# Angular spacing resolves both ends of low-concentration beta distributions.
ANGLES = np.linspace(0, np.pi, 41)
EDGES = (1 - np.cos(ANGLES)) / 2
NODES = (1 - np.cos((ANGLES[1:] + ANGLES[:-1]) / 2)) / 2


class ReadModel:
    def __init__(self, ref, alt):
        self.ref = np.asarray(ref, dtype=float)
        self.alt = np.asarray(alt, dtype=float)
        self.depth = self.ref + self.alt
        self.covered = self.depth > 0
        self.dropout = np.full(ref.shape[1], 0.36)
        self.balance = np.full(ref.shape[1], 0.49)
        self.concentration = np.full(ref.shape[1], 2.2)
        self.error = self.estimate_errors()

    def binomial(self, p):
        return self.alt * np.log(p) + self.ref * np.log1p(-p)

    def amplification(self, error, balance, concentration, moments=False, weights=None):
        cumulative = betainc(balance * concentration, (1 - balance) * concentration,
                             EDGES[:, None])
        masses = np.maximum(np.diff(cumulative, axis=0), 1e-300)
        logs = np.log(masses)
        result = np.full(self.depth.shape, -np.inf)
        if moments:
            pieces = []
        for node, logmass in zip(NODES, logs):
            prob = error + (1 - 2 * error) * node
            term = self.binomial(prob) + logmass
            result = np.logaddexp(result, term)
            if moments:
                pieces.append(term)
        if moments:
            conditional = [np.sum(np.exp(term - result) * weights, axis=0) for term in pieces]
            return result, np.asarray(conditional)
        return result

    def likelihoods(self):
        wild = self.binomial(self.error)
        hom = self.binomial(1 - self.error)
        middle = self.amplification(self.error, self.balance, self.concentration)
        het = np.logaddexp(np.log(self.dropout / 2) + np.logaddexp(wild, hom),
                           np.log1p(-self.dropout) + middle)
        return wild, hom, middle, het

    def estimate_errors(self):
        m = self.depth.shape[0]
        scores = np.full(m, -np.inf)
        estimates = np.full(m, 0.006)
        for error in (0.0008, 0.002, 0.0045, 0.008, 0.013, 0.021, 0.033, 0.05,
                      0.074, 0.10, 0.13, 0.16, 0.195, 0.23, 0.265):
            wild = self.binomial(error)
            hom = self.binomial(1 - error)
            middle = self.amplification(error, np.array([0.48]), np.array([2.2]))
            het = np.logaddexp(np.log(0.18) + np.logaddexp(wild, hom), np.log(0.64) + middle)
            odds = het - wild
            fraction = np.full((m, 1), 0.14)
            for _ in range(16):
                called = expit(odds + np.log(fraction / (1 - fraction))) * self.covered
                fraction = (called.sum(axis=1, keepdims=True) + 0.08) / (
                    self.covered.sum(axis=1, keepdims=True) + 1.4)
            score = (wild + np.logaddexp(np.log1p(-fraction), np.log(fraction) + odds)).sum(axis=1)
            score -= 12 * error + (1.3 if error > 0.05 else 0)
            improve = score > scores
            scores[improve] = score[improve]
            estimates[improve] = error
        return estimates[:, None]

    def calibrate(self, genotypes, keep, rounds=2, mutant_weights=None):
        """Estimate amplification parameters from covered marker calls."""
        training_calls = genotypes if mutant_weights is None else mutant_weights
        het_mask = training_calls * self.covered * keep[None, :]
        nonmutant = (1 - genotypes) * self.covered * keep[None, :]
        for _ in range(rounds):
            wild, hom, middle, het = self.likelihoods()
            middle_weight = np.exp(np.log1p(-self.dropout) + middle - het) * het_mask
            nhet = het_mask.sum(axis=0)
            self.dropout = np.clip((nhet - middle_weight.sum(axis=0) + 5 * 0.36) /
                                   (nhet + 5), 0.04, 0.86)
            _, mass = self.amplification(self.error, self.balance, self.concentration,
                                         moments=True, weights=middle_weight)
            effective = mass.sum(axis=0)
            prior = 8
            mean = (NODES @ mass + prior * 0.48) / (effective + prior)
            square = (NODES**2 @ mass + prior * (0.48**2 + 0.48 * 0.52 / 3.2)) / (effective + prior)
            self.balance = np.clip(mean, 0.19, 0.65)
            self.concentration = np.clip(mean * (1 - mean) / np.maximum(square - mean**2, 0.002) - 1,
                                         0.65, 25)

            # Suppress residual mutant contamination when refining error on
            # wild-type calls. This also limits leverage from deep outliers.
            weight = nonmutant * expit(5 - (het - wild))
            alt = (self.alt * weight).sum(axis=1, keepdims=True)
            depth = (self.depth * weight).sum(axis=1, keepdims=True)
            updated = (alt + 50 * self.error) / (depth + 50)
            self.error = np.clip(updated, np.maximum(0.00035, 0.53 * self.error),
                                 np.minimum(0.29, 1.7 * self.error))

    def odds(self):
        wild, _, _, het = self.likelihoods()
        return np.where(self.covered, het - wild, 0.0)

    def profile_sites(self, keep, branches):
        """Marginalize background error for each possible mutation branch."""
        n = len(branches)
        shape = (len(self.depth), n + 1)
        marginal = np.full(shape, -np.inf)
        active_sites = self.covered[:, keep].any(axis=1)
        for factor in (0.52, 0.72, 1.0, 1.35, 1.85):
            error = np.clip(self.error * factor, 0.00025, 0.295)
            wild = self.binomial(error)
            hom = self.binomial(1 - error)
            middle = self.amplification(error, self.balance, self.concentration)
            het = np.logaddexp(np.log(self.dropout / 2) + np.logaddexp(wild, hom),
                               np.log1p(-self.dropout) + middle)
            reference = wild[:, keep].sum(axis=1)
            evidence = np.empty(shape)
            evidence[:, :n] = (het[:, keep] - wild[:, keep]) @ branches.T
            evidence[:, n] = 0
            evidence += (reference - 1.7 * np.log(factor)**2 - 9 * error[:, 0])[:, None]
            marginal = np.logaddexp(marginal, evidence)
        odds = marginal[:, :n] - marginal[:, n, None]
        odds[~active_sites] = 0
        return odds

    def fitted_singlet_score(self, cell, genotype):
        """Profile a competing singlet over the admitted amplification parameters."""
        rows = genotype.astype(bool) & self.covered[:, cell]
        if not rows.any():
            return 0.0
        ref, alt = self.ref[rows, cell], self.alt[rows, cell]
        error = self.error[rows, 0]
        adjusted = error + (1 - 2 * error) * NODES[:, None]
        kernel = np.log(adjusted) * alt + np.log1p(-adjusted) * ref
        wild = np.log(error) * alt + np.log1p(-error) * ref
        hom = np.log1p(-error) * alt + np.log(error) * ref

        def objective(parameters):
            mu, rho, dropout = parameters
            cdf = betainc(mu * rho, (1 - mu) * rho, EDGES)
            masses = np.maximum(np.diff(cdf), 1e-300)
            continuous = logsumexp(kernel + np.log(masses)[:, None], axis=0)
            model = np.logaddexp(np.log(dropout / 2) + np.logaddexp(wild, hom),
                                 np.log1p(-dropout) + continuous)
            return -float(np.clip(model - wild, -7, 22).sum())

        natural = (self.balance[cell], min(self.concentration[cell], 12), self.dropout[cell])
        result = minimize(objective, natural, method="L-BFGS-B",
                          bounds=((0.19, 0.68), (0.68, 14), (0.03, 0.86)),
                          options={"maxiter": 24})
        return -min(result.fun, objective(natural))

    def doublet_odds(self):
        """Likelihood ratios for one or two alternate copies among four."""
        wild = self.binomial(self.error)
        hom = self.binomial(1 - self.error)
        qdrop = np.minimum(0.45, self.dropout / 2)
        components = {0: wild, 1: hom}
        for dosage in (0.25, 1 / 3, 0.5, 2 / 3, 0.75):
            components[dosage] = self.amplification(self.error, np.array([dosage]),
                                                     self.concentration)
        output = []
        for copies in (1, 2):
            weights = {}
            for a in range(copies + 1):
                for b in range(5 - copies):
                    if a + b:
                        fraction = a / (a + b)
                        weights[fraction] = weights.get(fraction, 0) + (
                            comb(copies, a) * comb(4 - copies, b) *
                            (1 - qdrop)**(a + b) * qdrop**(4 - a - b) / (1 - qdrop**4))
            ll = logsumexp([components[q] + np.log(weight) for q, weight in weights.items()], axis=0)
            output.append(np.where(self.covered, ll - wild, 0.0))
        return output
