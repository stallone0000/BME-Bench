import numpy as np
from engine import Tissue
class ModelInference:
    def __init__(self,case):
        self.case=case
        self.coeff=Tissue(case).A
    def run(self):
        focus,d,picks=self.estimate()
        maps=self.propagate(dict(regions=__import__("torch").from_numpy(d)))
        return dict(focus=focus,d=d,picks=picks,maps=maps,lead=self.select(maps),coeff=self.coeff)
