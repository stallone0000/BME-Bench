import numpy as np
from runner import process

fs = 100
t = np.arange(450) / fs
raw = np.array([np.column_stack([np.cos(6*t), 0.2*np.sin(w*t), 9.81+np.sin(4*t)])
                for w in (29, 30, 31)])
print(process(raw, fs).shape)
