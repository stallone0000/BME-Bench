from trainer import propose, observations, RppgEstimatorTrainer
import torch
import numpy as np
from phantom import generate_suite
torch.set_num_threads(1)
pair=generate_suite()[5][1][5][0]
x=pair['X_cal']
engine = RppgEstimatorTrainer()
memory={}
head=propose(observations(x,memory),np.zeros((10,3)),np.zeros((10,3)),memory)
print('Gain',pair['a'] @ engine.continue_tta(x,head).ravel())
