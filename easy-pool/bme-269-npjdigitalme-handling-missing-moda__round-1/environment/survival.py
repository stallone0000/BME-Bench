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
        loss = (- (sum_diff_in_observed) / n_observed).reshape((-1,))
        return loss

    def forward(self, y_pred,  labels, **_):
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
        raise NotImplementedError


def restore_joint(central, local, x):
    """Return central-scale descriptors on the original support, (n, 3, 16)."""
    raise NotImplementedError
