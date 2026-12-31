import torch
from runner import MedicalRunner, modulation


def reconstruct(x1, pet, body, table, step, xt, sigma, region, organs):
    runner = MedicalRunner()
    scale = modulation(pet, region, organs)
    inputs = x1, pet, body, scale, table, step, xt, sigma

    def validate(x, low, high):
        if (type(x) is not torch.Tensor or x.shape != body.shape or x.dtype != torch.float32
                or x.device.type != "cpu" or not torch.isfinite(x).all()
                or x.min() < low or x.max() > high):
            raise ValueError("invalid output")
        return x.detach().clone()

    clean = validate(runner.diffusion.correct_source(*(z.clone() for z in inputs)), 0., 1.)
    score = validate(runner.predict(clean.clone(), *(z.clone() for z in inputs)), -50., 50.)
    endpoint = validate(runner.compute_pred_x0(step, xt, score), -1e-5, 1.00001)
    if max(clean[~body].abs().max(), endpoint[~body].abs().max()) > 1e-5:
        raise ValueError("nonzero exterior")
    return clean, endpoint
