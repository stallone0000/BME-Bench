"""Public in-process API."""
import numpy as np
from geometry_functions import SimulationGeometry
from electrophysiology_functions import ElectrophysiologyAPDmap
from ecg_functions import PseudoEcgTetFromVM


def reconstruct(case):
    geo = SimulationGeometry(case)
    ep = ElectrophysiologyAPDmap(geo)
    ecg = PseudoEcgTetFromVM(case, geo)
    nominal = ep.generate_node_apd(case['template'])
    d, r = ep.fit(case, nominal, ecg)
    return d, r, ecg.predict(case, d, r)
