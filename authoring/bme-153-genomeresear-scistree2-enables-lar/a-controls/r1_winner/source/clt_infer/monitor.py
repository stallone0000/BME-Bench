"""Process boundary for an atlas and a causal sequence of plasma libraries."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np


from threadpoolctl import threadpool_limits


def marker_confidence(genotypes, ref, alt):
    """Downweight probes with strong read support outside their atlas clade."""
    depth = ref + alt
    ref_fraction = np.divide(ref, depth, out=np.ones_like(depth, dtype=float), where=depth > 0)
    wild = genotypes == 0
    usable = wild & (ref_fraction >= 0.64)
    epsilon = (np.sum(alt * usable, axis=1) + 0.18) / (np.sum(depth * usable, axis=1) + 24)
    epsilon = np.clip(epsilon[:, None], 0.0008, 0.28)
    alternative = np.maximum(0.32, epsilon + 0.12)
    ratio = alt * np.log(alternative / epsilon) + ref * np.log((1 - alternative) / (1 - epsilon))
    evidence = np.clip((ratio - 2.8) / 3, 0, 1)
    compatible = np.sum(evidence * genotypes, axis=1)
    outliers = np.sum(evidence * wild, axis=1)
    replication = 1 - np.exp(-compatible / 2)
    precision = (compatible + 3.5) / (compatible + 3.5 + 2.5 * outliers)
    return np.clip(precision * (0.65 + 0.35 * replication), 0.24, 1)


def choose_probes(covariance, cross, noise, count):
    """Greedy weighted reduction of conditional prediction variance."""
    covariance = covariance.copy()
    cross = cross.copy()
    usable = np.ones(len(noise), dtype=bool)
    choices = []
    for _ in range(count):
        total = np.maximum(np.diag(covariance), 0) + noise
        value = np.einsum("ij,ij->j", cross, cross) / total
        value[~usable] = -np.inf
        site = int(value.argmax())
        choices.append(site)
        usable[site] = False
        reduction = covariance[:, site] / total[site]
        cross -= cross[:, site, None] * reduction[None, :]
        covariance -= np.outer(covariance[:, site], reduction)
    return choices


class Monitor:
    """Filter discrete founder histories under the two-compartment assay model."""

    def __init__(self, G, confidence=None):
        self.confidence = np.ones(len(G)) if confidence is None else confidence
        unique, self.inverse, counts = np.unique(G.T, axis=0, return_inverse=True,
                                                 return_counts=True)
        self.G = unique.T.copy()
        self.prior = counts / counts.sum()
        self.multiplicity = counts[self.inverse]
        self.mean = self.G @ self.prior
        centered = self.G - self.mean[:, None]
        self.gram = (centered.T @ centered) / self.G.shape[0]
        self.step = 1 / max(np.linalg.eigvalsh(self.gram)[-1], 1e-8)

    def design(self, capacity, error, depth):
        self.error = error
        self.depth = depth
        gains = (1 - 2 * error) * 0.21 / 2
        rate = error + gains * self.mean
        # Typical contrast in the observation between two different founders.
        quality = 0.103**2 * depth * gains**2 / (rate * (1 - rate))
        quality = np.clip(quality * self.confidence**2, 0.04, 8)
        # Diminishing returns for founder pairs that already have probes
        # distinguishing them. Pairs distant at many unassayed loci cost more.
        distance = (self.G.sum(axis=0)[:, None] + self.G.sum(axis=0)[None, :]
                    - 2 * (self.G.T @ self.G))
        risk = distance * self.prior[:, None] * self.prior[None, :]
        benefit = -np.expm1(-0.32 * quality)
        # Reserve several high-sensitivity probes for weak turnover, then
        # extend coverage to lineage pairs left poorly distinguished.
        centered = self.G - self.mean[:, None]
        genotype_covariance = (centered * self.prior) @ centered.T
        weak_effect = 0.058
        noise = rate * (1 - rate) / (0.92 * depth * gains**2 * self.confidence**2)
        chosen = choose_probes(weak_effect**2 * genotype_covariance,
                               weak_effect * genotype_covariance, noise, capacity // 4)
        for site in chosen:
            group = self.G[site]
            risk *= 1 - benefit[site] * (group[:, None] != group[None, :])
        for _ in range(capacity - len(chosen)):
            contrast = self.G * ((risk.sum(axis=1)[None, :] / 2) - self.G @ risk / 2)
            score = 4 * contrast.sum(axis=1) * benefit
            score[chosen] = -np.inf
            site = int(score.argmax())
            chosen.append(site)
            group = self.G[site]
            risk *= 1 - benefit[site] * (group[:, None] != group[None, :])
        self.panel = np.asarray(chosen)
        self.panel_genos = self.G[self.panel]
        return self.panel

    def select(self, first, count, renewal, lag, purity, switch):
        if first:
            self.x = self.prior[None, :].copy()
            self.z = self.mean[self.panel][None, :].copy()
            self.reported = self.prior.copy()
            self.mass = np.ones(1)
            self.founder = np.zeros(1, dtype=int)
            self.rng = np.random.default_rng(68293)
            switch = 1.0

        self.renewal = renewal
        self.purity = purity
        self.switch = switch
        self.effect = (1 - lag) * renewal
        remaining_x = (1 - renewal) * self.x
        self.base_z = lag * self.z + (1 - lag) * (remaining_x @ self.panel_genos.T)

        p = self.mass
        current = (1 - switch) * np.bincount(self.founder, weights=p, minlength=len(self.prior))
        current += switch * self.prior
        g = self.panel_genos
        centered_f = self.G - (self.G @ current)[:, None]
        centered_panel = centered_f[self.panel]
        f_cov = (centered_f * current) @ centered_panel.T
        base = self.base_z - p @ self.base_z
        weighted_base = p[:, None] * base
        carry_f = (1 - switch) * centered_f[:, self.founder] @ weighted_base
        cross_f = carry_f + self.effect * f_cov
        cov = base.T @ weighted_base + self.effect * (
            carry_f[self.panel] + cross_f[self.panel].T)
        cov = (cov + cov.T) / 2
        ancestral = self.G @ remaining_x.T
        ancestral -= (ancestral @ p)[:, None]
        panel_by_history = centered_panel[:, self.founder].T
        cross_x = ancestral @ (weighted_base + self.effect * (1 - switch) *
                               p[:, None] * panel_by_history) + renewal * cross_f

        z_mean = p @ self.base_z + self.effect * (g @ current)
        conversion = (1 - 2 * self.error[self.panel]) * purity / 2
        assay = self.error[self.panel] + conversion * z_mean
        noise = assay * (1 - assay) / (0.92 * self.depth[self.panel] * conversion**2) + 0.001
        cross = np.vstack((cross_f, 1.55 * cross_x))
        noise /= self.confidence[self.panel]**1.5
        self.selected = np.asarray(choose_probes(cov, cross, noise, count))
        return self.panel[self.selected]

    def update(self, alt, total):
        r = self.renewal
        g = self.panel_genos
        transition = np.broadcast_to(self.switch * self.prior,
                                     (len(self.mass), len(self.prior))).copy()
        transition[np.arange(len(self.mass)), self.founder] += 1 - self.switch
        log_weight = np.log(transition) + np.log(self.mass[:, None])
        for k, count, size in zip(self.selected, alt, total):
            if size == 0:
                continue
            error = self.error[self.panel[k]]
            response = error + (1 - 2 * error) * self.purity / 2 * (
                self.base_z[:, k, None] + self.effect * g[k])
            saturated = count / size
            comparison = (count * np.log(max(1e-12, saturated))
                          + (size - count) * np.log(max(1e-12, 1 - saturated)))
            log_likelihood = (count * np.log(response) + (size - count) * np.log1p(-response)
                              - comparison)
            # A small outlier component limits the effect of an atlas mismatch
            # at any one locus. A missing assay contributes no likelihood.
            confidence = self.confidence[self.panel[k]]
            log_weight += np.logaddexp(log_likelihood * (0.72 + 0.24 * confidence),
                                       -5.25 - 2 * confidence)
        joint = np.exp(log_weight - log_weight.max())
        joint /= joint.sum()
        influx = joint.sum(axis=0)
        posterior_x = (1 - r) * (joint.sum(axis=1) @ self.x) + r * influx
        discrepancy = posterior_x - ((1 - r) * self.reported + r * influx)
        burden_weight = 3.5
        target = influx + (burden_weight * r / (1 + burden_weight * r**2)) * discrepancy
        report = self.project(target, influx)
        self.reported = (1 - r) * self.reported + r * report

        budget = 768 if self.effect < 0.12 else 512
        state, self.mass = self.compress(joint.ravel(), budget)
        parent, self.founder = np.divmod(state, len(self.prior))
        self.x = (1 - r) * self.x[parent]
        self.x[np.arange(len(state)), self.founder] += r
        self.z = self.base_z[parent] + self.effect * g[:, self.founder].T
        result = report[self.inverse] / self.multiplicity
        return result / result.sum()

    def compress(self, probability, limit):
        # Keep high-mass states exactly and sample the remaining distribution
        # systematically. Duplicated samples share a single stored history.
        if len(probability) <= limit:
            return np.arange(len(probability)), probability
        heavy = probability >= 1 / limit
        head = np.flatnonzero(heavy)
        slots = limit - len(head)
        if slots == 0:
            return head, probability[head] / probability[head].sum()
        tail = np.where(heavy, 0, probability)
        cumulative = np.cumsum(tail)
        residual = cumulative[-1]
        if residual <= 0:
            return head, probability[head] / probability[head].sum()
        points = ((np.arange(slots) + self.rng.random()) / slots) * residual
        sample, count = np.unique(np.searchsorted(cumulative, points, side="right"), return_counts=True)
        mass = np.concatenate((probability[head], count * (residual / slots)))
        return np.concatenate((head, sample)), mass / mass.sum()

    def project(self, target, start):
        if target.min() >= 0:
            return target / target.sum()
        state = extrapolated = start
        acceleration = 1.0
        for _ in range(18):
            value = extrapolated - self.step * (self.gram @ (extrapolated - target))
            ordered = np.sort(value)[::-1]
            thresholds = (np.cumsum(ordered) - 1) / np.arange(1, len(value) + 1)
            offset = thresholds[ordered > thresholds][-1]
            updated = np.maximum(value - offset, 0)
            next_acceleration = (1 + np.sqrt(1 + 4 * acceleration**2)) / 2
            extrapolated = updated + ((acceleration - 1) / next_acceleration) * (updated - state)
            state, acceleration = updated, next_acceleration
        return state / state.sum()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--atlas', type=Path, required=True)
    args = p.parse_args()
    doublets = json.loads((args.atlas / 'doublets.json').read_text())['doublets']
    excluded = {d['cell'] for d in doublets}
    with np.load(args.input, allow_pickle=False) as data:
        keep = [c not in excluded for c in data['cell_names'].tolist()]
        genotypes = np.load(args.atlas / 'genotypes.npy')[:, keep].astype(float)
        confidence = marker_confidence(genotypes, data['ref_counts'][:, keep],
                                       data['alt_counts'][:, keep])
    threadpool_limits(limits=1, user_api="blas")
    model = Monitor(genotypes, confidence)
    for line in sys.stdin:
        msg = json.loads(line)
        op = msg.pop('op')
        for key, value in msg.items():
            if isinstance(value, list):
                msg[key] = np.asarray(value)
        answer = np.asarray(getattr(model, op)(**msg))
        if op == 'design':
            model.panel = answer
        print(json.dumps(answer.tolist(), allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
