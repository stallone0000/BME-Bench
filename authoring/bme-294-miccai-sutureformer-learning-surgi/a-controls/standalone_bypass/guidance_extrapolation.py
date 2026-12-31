"""Expose a separately computed trajectory to the evaluator."""
from forecast import generate_test_guidance as planner, SIZE, drift

def generate_test_guidance(obs_coords, obs_mask, n_pred, images, demos, context):
    context["plan"] = planner(obs_coords,obs_mask,n_pred,images,demos,context)
    context["horizon"] = n_pred
    return context["plan"]
