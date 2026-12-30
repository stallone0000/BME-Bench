# Modified for offline calibration, causal triage shifts, and capped uncertainty review.
import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import softmax

from src._panel_reduction import reduce


_MALIGNANT = np.array([1, 2, 4])


def _true_probabilities(predictions, labels):
    return predictions[:, np.arange(len(labels)), labels]


def _fit_weights(correct, sample_mass=None):
    count, cases = correct.shape
    if sample_mass is None:
        sample_mass = np.full(cases, 1 / cases)
    else:
        sample_mass = sample_mass / sample_mass.sum()

    # Scaling each case adds only a constant to the objective.
    correct = correct / correct.max(axis=0)

    def objective(weights):
        mixture = weights @ correct
        if np.any(mixture <= 0):
            mixture = np.maximum(mixture, np.finfo(np.float64).tiny)
        gradient = 0.12 * weights - correct @ (sample_mass / mixture)
        value = 0.06 * (weights @ weights) - sample_mass @ np.log(mixture)
        return value, gradient

    result = minimize(
        objective, np.full(count, 1 / count), jac=True, method="SLSQP",
        bounds=[(0, 1)] * count,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1,
                      "jac": lambda w: np.ones_like(w)}],
        options={"ftol": 1e-14, "maxiter": 100},
    )
    weights = np.maximum(result.x, 0)
    weights /= weights.sum()
    # Polish the KKT gap without relying on the optimizer's objective tolerance.
    for _ in range(40):
        _, gradient = objective(weights)
        entering = np.argmin(gradient)
        if weights @ gradient - gradient[entering] <= 2e-9:
            break
        active = np.flatnonzero(weights > 1e-12)
        restricted = gradient[active]
        if restricted.max() - restricted.min() > 1e-8 and len(active) > 1:
            relative = correct[active] / (weights @ correct)
            hessian = (relative * sample_mass) @ relative.T
            hessian.flat[::len(active) + 1] += 0.12
            difference = np.eye(len(active))[:, :-1] - np.eye(len(active))[:, -1:]
            direction = np.zeros(count)
            direction[active] = -difference @ np.linalg.solve(
                difference.T @ hessian @ difference, difference.T @ restricted
            )
            negative = direction < 0
            limit = min(1, np.min(-weights[negative] / direction[negative]))
        else:
            direction = -weights
            direction[entering] += 1
            limit = 1
        if direction @ objective(weights + limit * direction)[1] > 0:
            limit = brentq(lambda step: direction @ objective(weights + step * direction)[1],
                           0, limit, xtol=1e-14)
        weights += limit * direction
        weights = np.maximum(weights, 0)
        weights /= weights.sum()
    return weights


def search_weights(val_preds, labels):
    """Fit regularized simplex weights to the disjoint adjudication cohort."""
    return _fit_weights(_true_probabilities(np.asarray(val_preds), np.asarray(labels)))


def reduce_panel(probability, attribution, mass, k, max_weight):
    """Return a sparse, bounded mass vector for this patient's paired variants."""
    return reduce(probability, attribution, mass, k, max_weight)


def _logits(probabilities):
    logits = np.log(np.maximum(1e-12, probabilities))
    return logits - logits.mean(axis=-1, keepdims=True)


def _chart_context(chart):
    # The all-zero vector represents unavailable context in the validation cohort.
    symptoms = chart[:, 15:].reshape(-1, 6, 2)
    reported = symptoms.sum(axis=2)
    return np.column_stack((
        2 * (chart[:, 0] - 0.50),
        0.5 - reported.mean(axis=1),
        symptoms[:, :, 1] - 0.5 * reported,
        chart[:, 1:15] - 1 / 14,
    ))


class _Calibration:
    """Regularized logit calibration with shared slopes and class corrections."""

    def __init__(self, multimodal):
        self.multimodal = multimodal
        self.parameters = None

    def _features(self, chart_prob, context, weights, members):
        if self.multimodal:
            base = _logits(np.einsum("h,hnc->nc", weights, members))
            differences = _logits(members[:4]).transpose(1, 0, 2) - base[:, None]
            slopes = np.concatenate((base[:, None], differences), axis=1)
        else:
            base = _logits(chart_prob) * (1 - 0.30 * np.maximum(0, context[:, 1, None]))
            slopes = np.stack((base, base * context[:, 1, None]), axis=1)
        features = np.column_stack((np.ones(len(base)), base, context))
        return base, slopes, features

    def fit(self, chart_prob, context, weights, members, labels, mass):
        base, slopes, features = self._features(chart_prob, context, weights, members)
        n_slopes = slopes.shape[1]
        expected = np.eye(6)[labels]
        mass = mass / mass.sum()
        regularization = np.r_[
            [0.025, 0.09, 0.09, 0.09, 0.09] if self.multimodal else [0.025, 0.15],
            np.repeat(np.r_[0.035, np.full(6, 0.22), np.full(context.shape[1], 0.35)], 6),
        ]

        def objective(parameters):
            correction = np.einsum("nsc,s->nc", slopes, parameters[:n_slopes])
            logits = base + correction + features @ parameters[n_slopes:].reshape(-1, 6)
            logits -= logits.max(axis=1, keepdims=True)
            exponentials = np.exp(logits)
            normalizer = exponentials.sum(axis=1)
            loss = np.log(normalizer) - logits[np.arange(len(labels)), labels]
            error = mass[:, None] * (exponentials / normalizer[:, None] - expected)
            gradient = np.r_[np.einsum("nc,nsc->s", error, slopes), (features.T @ error).ravel()]
            return (
                mass @ loss + 0.5 * np.dot(regularization, parameters ** 2),
                gradient + regularization * parameters,
            )

        initial = np.zeros(len(regularization)) if self.parameters is None else self.parameters
        self.parameters = minimize(
            objective, initial, jac=True, method="L-BFGS-B",
            options={"ftol": 1e-10, "gtol": 2e-6, "maxiter": 70},
        ).x

    def predict(self, chart_prob, context, weights=None, members=None):
        base, slopes, features = self._features(chart_prob, context, weights, members)
        if self.parameters is None:
            return softmax(base, axis=1)
        n_slopes = slopes.shape[1]
        correction = np.einsum("nsc,s->nc", slopes, self.parameters[:n_slopes])
        correction += features @ self.parameters[n_slopes:].reshape(-1, 6)
        return softmax(base + correction, axis=1)


def _acquisition_features(probability, context):
    ranked = np.sort(probability, axis=1)
    confidence = ranked[:, -1]
    entropy = -np.sum(probability * np.log(np.maximum(probability, 1e-12)), axis=1)
    malignancy = probability[:, _MALIGNANT].sum(axis=1)
    features = np.column_stack((
        np.ones(len(probability)),
        2 * (1 - confidence),
        1 - ranked[:, -1] + ranked[:, -2],
        entropy,
        malignancy,
        4 * malignancy * (1 - malignancy),
        probability,
        context[:, :8],
    ))
    return features, confidence


def _member_signature(members):
    logits = _logits(members[:4])
    spread = np.sqrt(np.mean(np.var(logits, axis=1), axis=1))
    confidence = members[:4].max(axis=2).mean(axis=1)
    disagreement = np.abs(members[1:4] - members[0]).mean(axis=(1, 2))
    return np.r_[np.log(0.12 + spread[1:]), confidence[1:], disagreement]


def _conformal_scores(probability):
    scores = -probability.copy()
    malignant = _MALIGNANT[np.argmax(probability[:, _MALIGNANT], axis=1)]
    scores[np.arange(len(scores)), malignant] = -1
    return scores


class ClinicSession:
    """Stateful causal triage controller for a multi-day clinic shift."""

    def __init__(
        self, val_preds, val_labels, num_days, budget, daily_cap, alpha, feedback_lag,
    ):
        self.weights = search_weights(val_preds, val_labels)
        self.num_days = int(num_days)
        self.budget = int(budget)
        self.daily_cap = int(daily_cap)
        self.alpha = float(alpha)
        self.feedback_lag = int(feedback_lag)
        self._validation = np.asarray(val_preds, dtype=np.float64)
        self._labels = np.asarray(val_labels, dtype=np.int64)
        self._validation_context = np.zeros((len(val_labels), 22))
        self._chart_calibration = _Calibration(multimodal=False)
        self._image_calibration = _Calibration(multimodal=True)
        self._pending = {}
        self._history = []
        self._coverage_error = 0.0
        self._value_reference = None
        self._last_signature = None
        self._gain_model = None
        self._chart_missingness = 0.0
        self._coverage_buffer = 0.0

    def _chart_similarity(self, context):
        distance = (context[:, 1].mean() - self._chart_missingness) / 0.24
        return 0.52 + 0.48 * np.exp(-distance ** 2)

    def observe_feedback(self, day, labels):
        """Link an adjudication batch to forecasts available on its original day."""
        record = self._pending.pop(day)
        record["labels"] = np.asarray(labels, dtype=np.int64).copy()
        miss = 1 - record["set"][np.arange(len(labels)), labels].mean()
        self._coverage_error = 0.79 * self._coverage_error + 0.21 * (miss - self.alpha)
        self._history.append(record)

    def _cohorts(self, day, signature):
        prior = 0.10 + 0.90 * np.exp(-len(self._history) / 3.3)
        chart = [(self._validation[0], self._validation_context, self._labels,
                  np.full(len(self._labels), prior))]
        image = [(self._validation, self._validation_context, self._labels,
                  np.full(len(self._labels), prior))]
        for record in self._history:
            age = day - record["day"] - self.feedback_lag
            context = record["context"]
            decay = np.exp(-max(0, age) / 4.2) * self._chart_similarity(context)
            if decay < 0.025:
                continue
            labels = record["labels"]
            chart.append((record["chart"], context, labels, np.full(len(labels), decay)))
            indices = record["indices"]
            if len(indices):
                similarity = 1.0
                if signature is not None and len(indices) >= 4:
                    distance = (signature - record["signature"]) / np.array(
                        [0.52] * 3 + [0.21] * 3 + [0.095] * 3
                    )
                    similarity = 0.28 + 0.72 * np.exp(-np.mean(distance ** 2))
                image.append((
                    record["members"], context[indices], labels[indices],
                    np.full(len(indices), 1.7 * decay * similarity),
                ))
        return chart, image

    def _fit_chart(self, cohort):
        probability, context, labels, mass = map(np.concatenate, zip(*cohort))
        self._chart_calibration.fit(probability, context, None, None, labels, mass)

    def _fit_images(self, cohort, reliability=None):
        members = np.concatenate([row[0] for row in cohort], axis=1)
        context, labels, mass = map(np.concatenate, zip(*(row[1:] for row in cohort)))
        self.weights = _fit_weights(_true_probabilities(members, labels), mass)
        if reliability is not None:
            self.weights *= reliability
            self.weights /= self.weights.sum()
        self._image_calibration.fit(members[0], context, self.weights, members, labels, mass)

    def _fit_acquisition(self, cohort):
        features, targets, masses = [], [], []
        for members, context, labels, mass in cohort:
            chart = self._chart_calibration.predict(members[0], context)
            combined = self._image_calibration.predict(members[0], context, self.weights, members)
            case = np.arange(len(labels))
            gain = np.log(np.maximum(combined[case, labels], 1e-12)) - np.log(
                np.maximum(chart[case, labels], 1e-12)
            )
            design, confidence = _acquisition_features(chart, context)
            # Shrink the supervised value estimate toward the uncertainty heuristic.
            targets.append(np.clip(gain, -1.8, 2.8) - 0.42 * (1 - confidence))
            features.append(design)
            masses.append(mass)
        design = np.concatenate(features)
        gain = np.concatenate(targets)
        mass = np.concatenate(masses)
        mass /= mass.sum()
        gram = (design.T * mass) @ design
        penalty = np.full(len(gram), 0.13)
        penalty[0] = 0.018
        penalty[-8:] = 0.24
        gram.flat[::len(gram) + 1] += penalty
        self._gain_model = np.linalg.solve(gram, design.T @ (mass * gain))

    def select_acquisitions(
        self, day, chart, chart_probs, remaining_budget, remaining_days
    ):
        """Allocate slots by estimated information value with shift-wide pacing."""
        context = _chart_context(chart)
        self._chart_missingness = context[:, 1].mean()
        recent = self._history[-4:]
        if recent:
            past = np.mean([record["context"][:, 1].mean() for record in recent])
            self._coverage_buffer = min(0.027, 0.055 * max(0, self._chart_missingness - past))
        chart_cohort, image_cohort = self._cohorts(day, self._last_signature)
        self._fit_chart(chart_cohort)
        self._fit_images(image_cohort)
        self._fit_acquisition(image_cohort)
        probability = self._chart_calibration.predict(chart_probs, context)
        features, confidence = _acquisition_features(probability, context)
        value = features @ self._gain_model + 0.42 * (1 - confidence)
        value += 0.09 * context[:, 1]
        maximum = min(len(chart), self.daily_cap, remaining_budget)
        minimum = min(maximum, max(0, remaining_budget - (remaining_days - 1) * self.daily_cap))
        selected = np.zeros(len(chart), dtype=bool)
        if not maximum:
            return selected

        pace = remaining_budget / max(1, remaining_days)
        ranked = np.argsort(-value, kind="stable")
        nominal = min(len(chart), max(1, round(pace)))
        batch_value = value[ranked[:nominal]].mean()
        if self._value_reference is None:
            self._value_reference = batch_value
        adjustment = 0.30 * pace * np.tanh((batch_value - self._value_reference) / 0.13)
        adjustment *= min(1, (remaining_days - 1) / 4)
        self._value_reference = 0.87 * self._value_reference + 0.13 * batch_value
        reserve = 0.075 * pace if day < self.num_days / 2 else 0
        count = int(np.clip(round(pace + adjustment - reserve), minimum, maximum))
        exploration = count // 7 if count < len(chart) else 0
        exploit = count - exploration
        selected[ranked[:exploit]] = True
        if exploration:
            # Spread exploration across patients outside the highest value group.
            pool = ranked[exploit:]
            rng = np.random.default_rng(713 + day)
            selected[rng.choice(pool, size=exploration, replace=False)] = True
        return selected

    def _diagnosis_sets(self, day, probability, acquired):
        values, masses = [], []
        prior = 0.10 + 0.90 * np.exp(-len(self._history) / 3.3)
        # Represent the acquisition mixture in the disjoint validation cohort.
        fraction = acquired.mean()
        for multimodal, share in ((False, 1 - fraction), (True, fraction)):
            if share == 0:
                continue
            model = self._image_calibration if multimodal else self._chart_calibration
            modes = self._validation if multimodal else None
            estimated = model.predict(
                self._validation[0], self._validation_context, self.weights, modes
            )
            values.append(_conformal_scores(estimated)[np.arange(len(estimated)), self._labels])
            masses.append(np.full(len(estimated), prior * share))

        for record in self._history:
            age = max(0, day - record["day"] - self.feedback_lag)
            context, chart = record["context"], record["chart"]
            decay = np.exp(-age / 4.8) * self._chart_similarity(context)
            if decay < 0.025:
                continue
            estimated = self._chart_calibration.predict(chart, context)
            indices = record["indices"]
            if len(indices):
                estimated[indices] = self._image_calibration.predict(
                    chart[indices], context[indices], self.weights, record["members"]
                )
            labels = record["labels"]
            score = _conformal_scores(estimated)[np.arange(len(chart)), labels]
            values.append(score)
            masses.append(np.full(len(chart), decay))

        values = np.concatenate(values)
        masses = np.concatenate(masses)
        current = _conformal_scores(probability)
        # The current calibrated forecasts supply a small covariate-adaptive prior.
        values = np.r_[values, current.ravel()]
        masses = np.r_[masses, probability.ravel() * (0.18 * masses.sum() / len(probability))]
        order = np.argsort(values, kind="stable")
        cumulative = np.cumsum(masses[order])
        buffer = min(0.014, 0.14 * self.alpha) + self._coverage_buffer
        miscoverage = np.clip(self.alpha - buffer - 0.42 * self._coverage_error,
                              0.46 * self.alpha, 1.28 * self.alpha)
        target = min(cumulative[-1], (1 - miscoverage) * (cumulative[-1] + 1))
        index = min(len(order) - 1, np.searchsorted(cumulative, target))
        return current <= values[order[index]] + 1e-12

    def predict_day(self, day, chart, chart_probs, acquired, member_probs):
        """Calibrate diagnostic probabilities and form adaptive conformal sets."""
        context = _chart_context(chart)
        indices = np.flatnonzero(acquired)
        probability = self._chart_calibration.predict(chart_probs, context)
        signature = _member_signature(member_probs) if len(indices) else None
        if len(indices):
            reliability = None
            if len(indices) >= 8:
                self._last_signature = signature
            _, image_cohort = self._cohorts(day, self._last_signature)
            if len(indices) >= 8:
                reference = np.average(
                    [_member_signature(row[0]) for row in image_cohort], axis=0,
                    weights=[row[3].sum() for row in image_cohort],
                )
                compression = np.maximum(0, reference[:3] - signature[:3] - 0.30)
                reliability = np.r_[1, np.exp(-0.55 * compression), np.exp(-0.22 * compression[0])]
            self._fit_images(image_cohort, reliability)
            probability[indices] = self._image_calibration.predict(
                chart_probs[indices], context[indices], self.weights, member_probs
            )
        prediction_set = self._diagnosis_sets(day, probability, acquired)
        self._pending[day] = {
            "day": day,
            "chart": chart_probs.copy(),
            "context": context,
            "indices": indices,
            "members": member_probs.copy(),
            "signature": signature,
            "set": prediction_set.copy(),
        }
        return self.weights.copy(), probability, prediction_set
