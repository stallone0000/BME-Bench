import numpy as np
from fl_sim_client import Client
from fl_sim_server import Server

s = np.full((64,1200),.4)
r = np.zeros((2,1200))
r[0] = np.sin(np.arange(1200)/60)
a = Client().execute_training_loop(s,r,r*.5,np.zeros((2,64)))
b = Server().execute_FL_loop(np.stack([a]*8))
c = Client().execute_training_loop(s,r,r*.5,b)
for w in [a,b,c]:
    assert w.shape == (2,64) and w.dtype == np.float64 and np.isfinite(w).all()
print("interfaces OK")
