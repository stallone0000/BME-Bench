import numpy as np
from pathlib import Path


class Lookups:
    def __init__(self):
        Lookups.hu_to_rsp(self)
        self.hu_to_rsp = np.array(self.hu_to_rsp)
        self.id_wed, self.sigma = np.loadtxt(Path(__file__).with_name("beam.dat")).T

    def hu_to_rsp(self):
        self.hu_to_rsp = [
            [-2.80, 0.0026],
            [794.05, 0.7933],
            [800.42, 0.80000],
            [899.03, 0.94855],
            [1024.72, 1.02548],
            [1075.93, 1.07548],
            [1136.03, 1.08798],
            [1150.42, 1.09519],
            [1254.20, 1.1432],
            [1428.17, 1.2313],
            [1823.79, 1.4210],
            [2410.21, 1.7041],
        ]

