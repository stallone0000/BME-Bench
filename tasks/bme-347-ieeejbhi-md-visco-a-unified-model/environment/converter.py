import torch
from approximation import Approximation
from refinement import Refinement, TwoStageScalingModel


@torch.no_grad()
def convert(record):
    batch = {k: torch.from_numpy(v.copy()) for k, v in record.items()}
    batch["x"] = batch["observed"]
    model = TwoStageScalingModel(Approximation(), Refinement()).eval()
    result = model(batch)
    e = result["extras"]
    return (
        e["weights"],
        torch.cat([e["y_pred_sbp"], e["y_pred_dbp"]], 1),
        e["ecg"],
        result["predictions"][:, 0],
    )
