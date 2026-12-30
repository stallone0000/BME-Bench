"""Fixed review and causal triage shift interface. Inputs and outputs use CPU binary64."""
import numpy as np
import torch
from src.ensemble import ClinicSession, reduce_panel, search_weights
from src.interpretability_vision import explain
from src.panel import Camera, Panel


def _commit(value, shape, dtype=np.float64):
    arr = np.asarray(value)
    if arr.shape != shape or arr.dtype != dtype:
        raise ValueError("invalid output shape or dtype")
    # Returned buffers may be reused by a session. Commit an independent snapshot.
    return arr.copy()


def _call(fn, *args):
    arrays = [x.numpy() if isinstance(x, torch.Tensor) else x
              for x in args if isinstance(x, (np.ndarray, torch.Tensor))]
    before = [x.copy() for x in arrays]
    result = fn(*args)
    if any(not np.array_equal(x,y) for x,y in zip(before, arrays)):
        raise ValueError("input modified")
    return result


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
    weights = _commit(_call(search_weights, val_preds, labels), (5,))
    with torch.no_grad():
        preds = panel.predict(image, chart).numpy()
    prob = np.average(preds, weights=weights, axis=0)
    attr = _commit(_call(explain, panel, weights, image, chart, regions, image_base, chart_base), (len(image), 14))
    w = _commit(_call(reduce_panel, prob, attr, mass, k, max_weight), (len(image),))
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
    session = _call(
        ClinicSession,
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
            _call(session.observe_feedback, day - int(feedback_lag), y_past)

        chart = stream.observe_charts(day)
        with torch.no_grad():
            chart_probs = panel.chart(chart).logits.softmax(-1).numpy()
        chart_np = chart.numpy()

        m = len(chart_np)
        acq = _commit(
            _call(session.select_acquisitions, day, chart_np, chart_probs,
                  remaining, int(num_days) - day),
            (m,), bool,
        )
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

        acquisitions.append(acq.copy())
        weights, prob, pred_set = _call(
            session.predict_day, day, chart_np, chart_probs, acq, member_probs
        )
        weights_out.append(_commit(weights, (5,)))
        probs_out.append(_commit(prob, (m, 6)))
        sets_out.append(_commit(pred_set, (m, 6), bool))

    return (
        np.stack(acquisitions, axis=0),
        np.stack(weights_out, axis=0),
        np.stack(probs_out, axis=0),
        np.stack(sets_out, axis=0),
    )
