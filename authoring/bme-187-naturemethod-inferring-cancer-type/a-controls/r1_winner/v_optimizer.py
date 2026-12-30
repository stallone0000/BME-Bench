import torch
import vertex_labeling_util as vutil

def filter_batch_pareto(ret, obj_indices=(0, 1, 2)):
    """
    Filter a single batch result tuple to keep only Pareto-optimal solutions.

    Args:
        ret: (V, soft_V, T, poly_res, metrics) as returned by migration_history_optimization
        obj_indices: which elements of metrics are the parsimony objectives

    Returns:
        Same format tuple with dominated solutions removed
    """
    V, soft_V, T, poly_res, metrics = ret
    n = V.shape[0]
    if n <= 1:
        return ret

    # Build per-solution metrics and indices as opaque "solutions"
    batch_metrics = [tuple(metrics[j][i].item() for j in obj_indices) for i in range(n)]
    indices = list(range(n))

    _, kept_indices = vutil.pareto_front(indices, batch_metrics)

    keep = torch.tensor(kept_indices, dtype=torch.long, device=V.device)
    V = V[keep]
    soft_V = soft_V[keep]
    if T.dim() == 3:
        T = T[keep]
    metrics = tuple(m[keep] for m in metrics)

    return (V, soft_V, T, poly_res, metrics)

def infer(trees, organs):
    """Return the shared weights and one weighted panel per patient."""
    from lineage_archive import infer as infer_cohort

    return infer_cohort(trees, organs)
