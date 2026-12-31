"""Modified study-level extract. Extend the metadata join and group analysis here."""
import numpy as np


def link(pilot, target):
    """Return trace-to-archive weights in each batch."""
    raise NotImplementedError


def run_single(target, weights):
    """Return the four audit tensors as a dict."""
    predicted_answer = target["prediction"]
    correct_answer = target["answer"]
    correct = (predicted_answer[:, :, None, :] == correct_answer[:, None, :, :]).astype(int)
    tool_used = target["edges"].sum(axis=-2) > 0
    # The former question_id -> case_id lookup is unavailable in these exports.
    raise NotImplementedError
