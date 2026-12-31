"""Adapted survival loss and site integration points."""

import numpy as np
import torch


class CoxLoss(torch.nn.Module):
    def __init__(self):
        super(CoxLoss, self).__init__()

    @staticmethod
    def get_R_matrix(survival_time):
        return survival_time[None, :] >= survival_time[:, None]

    def neg_par_log_likelihood(self, pred, labels):
        """
        Calculate the average Cox negative partial log-likelihood
        Input:
            pred: linear predictors from trained model.
            survival_time: survival time from ground truth
            survival_event: survival event from ground truth: 1 for event and 0 for censored
        Output:
            cost: the survival cost to be minimized
        """
        survival_time = labels[:, 1]
        survival_event = labels[:, 0].reshape((-1, 1))
        pred = pred.reshape((-1, 1))
        n_observed = torch.sum(survival_event)
        R_matrix = self.get_R_matrix(survival_time)
        R_matrix = R_matrix.to(pred)

        risk_set_sum = R_matrix.mm(torch.exp(pred))
        diff = pred - torch.log(risk_set_sum)
        sum_diff_in_observed = torch.transpose(diff, 0, 1).mm(survival_event)
        loss = (-(sum_diff_in_observed) / n_observed).reshape((-1,))
        return loss

    def forward(self, y_pred, labels, **_):
        """
        Compute the loss.
        Parameters
        ----------
        y_pred : torch.Tensor
        labels : torch.Tensor
        Returns
        -------
        loss : torch.Tensor
            Loss value.
        """
        loss = self.neg_par_log_likelihood(y_pred, labels)
        return loss

    def calibrate(self, score, labels):
        """Return a positive slope and the three baseline cumulative hazards."""
        from scipy.optimize import brentq

        t = labels[:, 1].astype(int)
        e = labels[:, 0]
        count = np.bincount(t, e)

        def at_risk(v):
            return np.bincount(t, v)[::-1].cumsum()[::-1]

        def gradient(b):
            w = np.exp(b * score)
            return count @ (at_risk(score * w) / at_risk(w)) - e @ score

        b = (
            0.25
            if gradient(0.25) >= 0
            else 2.0
            if gradient(2.0) <= 0
            else brentq(gradient, 0.25, 2.0)
        )
        increments = count / at_risk(np.exp(b * score))
        return b, np.array([increments[: k + 1].sum() for k in (12, 36, 60)])


def modes(x, cutoff):
    eig, vec = np.linalg.eigh(x.T @ x / len(x))
    keep = eig > max(cutoff, 6 * np.median(eig))
    return vec[:, keep] * np.sqrt(eig[keep])


def panel(c, l):
    # Infer the two transfer functions in central factor coordinates.
    mu = c.mean(0)
    bio = modes(c - mu, 0.05)
    covariates = np.column_stack((np.ones(len(c)), (c - mu) @ np.linalg.pinv(bio.T)))
    delta = l - c
    trim = np.clip(delta - np.median(delta, axis=0), -1.65, 1.65)
    v = np.linalg.eigh(np.cov(trim.T))[1][:, -1]
    route = (trim - trim.mean(0)) @ v > 0
    for scale in (1.0, 0.6, 0.45, 0.38):
        if min(route.sum(), (~route).sum()) < 15:
            route = np.arange(len(c)) % 2 == 0
        estimates = []
        for group in (route, ~route):
            a, b = covariates[group], delta[group]
            d = b.copy()
            for _ in range(6):
                coef = np.linalg.lstsq(a, d, rcond=None)[0]
                fit = a @ coef
                d = fit + np.clip(b - fit, -scale, scale)
            estimates.append(coef)
        err = np.array([delta - covariates @ coef for coef in estimates])
        route = np.minimum(err**2, 1.2).sum(2).argmin(0) == 0

    # Estimate shared technical directions and refit both versions after
    # removing sparse extraction errors in the paired residuals.
    design = np.hstack((covariates * route[:, None], covariates * ~route[:, None]))
    z = delta.copy()
    for scale in (1.0, 0.65, 0.42, 0.32, 0.28, 0.28, 0.28, 0.28):
        coef = np.linalg.lstsq(design, z, rcond=None)[0]
        residual = z - design @ coef
        robust = np.clip(residual, -max(1.0, scale), max(1.0, scale))
        basis = modes(robust, 0.22)
        fitted = design @ coef + residual @ basis @ np.linalg.pinv(basis)
        z = fitted + np.clip(delta - fitted, -scale, scale)
    tech = modes(z - design @ coef, 0.22)
    return mu, bio, tech, np.split(coef, 2)


def decode(x, mu, bio, tech, coef):
    # Competing robust explanations with missing coordinates marginalized.
    basis = np.column_stack((bio + coef[1:].T, tech))
    mask = np.isfinite(x)
    y = np.nan_to_num(x - mu - coef[0])
    weights = mask.astype(float)
    penalty = 0.014 * np.eye(basis.shape[1])
    for scale in (1.0, 0.55, 0.34, 0.26, 0.28, 0.4, 0.5, 0.5):
        normal = basis.T @ (weights[:, :, None] * basis) + penalty
        rhs = (weights * y) @ basis
        factors = np.linalg.solve(normal, rhs[..., None])[..., 0]
        residual = y - factors @ basis.T
        weights = mask / (
            1 + (residual / scale) ** (2 if scale < 0.4 or scale >= 0.55 else 6)
        )
    deviance = np.sum(mask * np.minimum(residual**2, 0.42), 1) + 0.014 * np.sum(
        factors**2, 1
    )
    out = mu + factors[:, : bio.shape[1]] @ bio.T + 0.20 * weights * residual
    return deviance, out


def restore_joint(central, local, x):
    # Joint protocol classification, then expert regressions and robust
    # reconstructions with stream-specific biological and nuisance spaces.
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1, user_api="blas"):
        c, l, values = (v.reshape(len(v), -1) for v in (central, local, x))
        mu, bio, tech, estimates = panel(c, l)
        d0, d1 = [decode(values, mu, bio, tech, a)[0] for a in estimates]
        # Keep all three branches aligned to the selected version.
        group = d0 < d1
        out = np.empty_like(x)
        for m in range(3):
            sl = slice(m * 16, (m + 1) * 16)
            # Re-express the joint expert in its local biological basis.
            basis = modes(c[:, sl] - mu[sl], 0.05)
            # Project through central scores using marginal covariances.
            project = np.linalg.pinv(basis) @ bio[sl]
            for take, coef in zip((group, ~group), estimates):
                mapped = np.vstack((coef[0, sl], project @ coef[1:, sl]))
                _, pred = decode(values[take, sl], mu[sl], basis, tech[sl], mapped)
                out[take, m] = pred
        return np.where(np.isfinite(x), out.clip(-12, 12), np.nan)
