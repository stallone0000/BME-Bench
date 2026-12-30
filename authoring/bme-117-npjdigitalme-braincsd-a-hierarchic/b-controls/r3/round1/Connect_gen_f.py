"""Subject and matched-cohort connectivity."""

from torch import nn

from recovery import connectivity


class generator(nn.Module):
    def forward(self, individual, scan, series, context):
        return connectivity(individual, scan, series, context)
