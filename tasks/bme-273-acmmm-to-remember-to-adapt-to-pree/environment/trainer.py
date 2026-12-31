import math
import numpy as np
import torch
import torch.nn.functional as F
from utils.util import observations, cal_psd_hr


# BEGIN EDIT
def propose(evidence, student, teacher, memory):
    """Return the proposed optical head, shape (10, 3). Editable."""
    raise NotImplementedError
# END EDIT


class RppgEstimatorTrainer:
    """One continual stream. The small residual head lives across clips."""

    def __init__(self):
        self.student = torch.zeros(10, 3)
        self.teacher = self.student.clone()

    def continue_tta(self, video, proposal):
        clip_input = torch.tensor(video, dtype=torch.float32)
        base = torch.tensor(proposal, dtype=torch.float32)
        orig_params = (0.8 * self.student).requires_grad_()
        # Each crop leaves out two neighboring skin patches.
        masks = torch.ones(9, 10, 1)
        for i in range(8):
            masks[i+1, [i, (i+1) % 8]] = 0
        augment_inputs = (masks[:, None] * clip_input).flatten(2)

        def predict(residual):
            return augment_inputs @ (base + residual).flatten()

        rppg = predict(orig_params)
        psds = cal_psd_hr(rppg)
        augment_rppgs = predict(self.teacher)[1:]
        augment_psds = cal_psd_hr(augment_rppgs)

        def confidence(views, reference):
            diff = F.normalize(views, dim=1) - F.normalize(reference, dim=0)
            return torch.exp(-torch.norm(diff, dim=1))

        confidence_scores = (confidence(augment_rppgs, rppg[0])
                             + confidence(augment_psds, psds[0])) / 2
        uncertainty = 1 - confidence_scores
        pseudo_label = (confidence_scores.detach().unsqueeze(1) * augment_psds).mean(0)
        fisher_grads, = torch.autograd.grad(uncertainty.mean(), orig_params, retain_graph=True)
        means = fisher_grads.mean(1)
        fim_matrix = torch.outer(means, means)
        fim_matrix.diagonal().copy_(fisher_grads.square().mean(1))
        diag_fim = torch.diag(fim_matrix)
        protected = torch.argsort(diag_fim, stable=True)[:5]
        related = torch.argsort(fim_matrix[protected], descending=True, stable=True)[:, :2]
        frozen = set(protected.tolist() + related.flatten().tolist())

        losses = -(psds.log() * pseudo_label).sum(1)
        future_grads, = torch.autograd.grad(losses[1::2].mean(), orig_params, retain_graph=True)
        current_grads, = torch.autograd.grad(losses[0], orig_params)
        self.student = orig_params.detach().clone()
        for i in range(len(diag_fim)):
            if i in frozen:
                continue
            current_grad = current_grads[i]
            future_grad = future_grads[i]
            if min(torch.norm(current_grad), torch.norm(future_grad)) < 1e-8:
                continue
            cos_value = torch.dot(current_grad, future_grad) / (
                torch.norm(current_grad) * torch.norm(future_grad))
            if cos_value > 0:
                weight = torch.norm(future_grad) * (cos_value - math.sqrt(2)/2) / torch.norm(current_grad)
                weight_exp = 1 / (1 + torch.exp(-weight))
                self.student[i] -= 0.009 * weight_exp * current_grad / (1 + torch.norm(current_grad))

        alpha = 0.90
        self.teacher = alpha * self.teacher + (1 - alpha) * self.student
        return (base + self.student).numpy().astype(float)
