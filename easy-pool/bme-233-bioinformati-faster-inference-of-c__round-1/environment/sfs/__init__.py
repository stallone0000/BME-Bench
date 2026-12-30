"""Finite sample spectrum interface."""

from collections import OrderedDict

from .operators import lift_cm_aux
from .migration import lift_cm
from .lift import pack


def evaluate(ns, epochs, rank, probes):
    axes = OrderedDict(zip("AB", (n + 1 for n in ns)))
    aux = lift_cm_aux(axes, [("A", "B"), ("B", "A")])
    transfer, branch = lift_cm(aux, epochs)
    archive = pack(transfer, branch, ns, rank)
    return (*archive, branch, transfer.transpose(0, 2, 1) @ probes, branch @ probes)
