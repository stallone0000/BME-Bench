"""Fixed review and causal triage shift interface. Inputs and outputs use CPU binary64."""
import numpy as np
import torch
from src.ensemble import ClinicSession, reduce_panel, search_weights
from src.interpretability_vision import explain
from src.panel import Camera, Panel


def restore(state):
    cameras = [
        Camera(
            torch.from_numpy(state[key + ".filters"]),
            torch.from_numpy(state[key + ".offsets"]),
        )
        for key in ("fixed", "joint.imaging_model")
    ]
    panel = Panel(*cameras)
    panel.load_state_dict({k: torch.from_numpy(v) for k, v in state.items()})
    return panel


def review(
    panel,
    val_preds,
    labels,
    image,
    chart,
    regions,
    mass,
    k,
    image_base,
    chart_base,
    max_weight,
):
    weights = search_weights(val_preds, labels)
    with torch.no_grad():
        preds = panel.predict(image, chart).numpy()
    prob = np.average(preds, weights=weights, axis=0)
    attr = explain(panel, weights, image, chart, regions, image_base, chart_base)
    w = reduce_panel(prob, attr, mass, k, max_weight)
    return weights, prob, attr, w


def run_shift(
    panel,
    val_preds,
    val_labels,
    stream,
    num_days,
    budget,
    daily_cap,
    alpha,
    feedback_lag,
):
    session = ClinicSession(
        val_preds,
        val_labels,
        int(num_days),
        int(budget),
        int(daily_cap),
        float(alpha),
        int(feedback_lag),
    )
    remaining = int(budget)
    acquisitions = []
    weights_out = []
    probs_out = []
    sets_out = []

    for day in range(int(num_days)):
        if day >= int(feedback_lag):
            y_past = stream.reveal_feedback(day - int(feedback_lag))
            session.observe_feedback(day - int(feedback_lag), y_past)

        chart = stream.observe_charts(day)
        with torch.no_grad():
            chart_probs = panel.chart(chart).logits.softmax(-1).numpy()
        chart_np = chart.numpy()

        acq = np.asarray(
            session.select_acquisitions(
                day, chart_np, chart_probs, remaining, int(num_days) - day
            ),
            dtype=bool,
        )
        if acq.shape != (len(chart_np),):
            raise ValueError("invalid acquisition mask shape")
        n_acq = int(acq.sum())
        if n_acq > min(int(daily_cap), remaining):
            raise ValueError("acquisition budget or daily capacity exceeded")
        remaining -= n_acq

        if n_acq > 0:
            idx = np.flatnonzero(acq)
            images_acq = stream.acquire_images(day, acq)
            with torch.no_grad():
                member_probs = panel.predict(images_acq, chart[idx]).numpy()
        else:
            member_probs = np.empty((5, 0, 6), dtype=np.float64)

        weights, prob, pred_set = session.predict_day(
            day, chart_np, chart_probs, acq, member_probs
        )
        acquisitions.append(acq)
        weights_out.append(np.asarray(weights, dtype=np.float64))
        probs_out.append(np.asarray(prob, dtype=np.float64))
        sets_out.append(np.asarray(pred_set, dtype=bool))

    return (
        np.stack(acquisitions, axis=0),
        np.stack(weights_out, axis=0),
        np.stack(probs_out, axis=0),
        np.stack(sets_out, axis=0),
    )
