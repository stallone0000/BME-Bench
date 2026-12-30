import numpy as np
from models.base import Deformation as Base
class Deformation(Base):
    def register(self,frame,initial):
        return initial[0],np.zeros(3),np.zeros(3),np.zeros(6),np.zeros(16)
