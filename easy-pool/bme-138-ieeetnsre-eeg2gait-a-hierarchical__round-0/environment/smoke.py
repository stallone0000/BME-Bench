import numpy as np
from graph import SensorGraph
from trajectory import Trajectory

g = np.random.default_rng(1)
xyz = g.normal(size=(59,3))*40
lead = g.normal(size=(59,12))
n = 48
z, d = SensorGraph.restore(g.normal(size=(n,59)), xyz, lead,
                           g.normal(size=(2,59,12))*.02,
                           g.normal(size=(59,8)), np.ones(59))
graph = SensorGraph(xyz,lead)
y = Trajectory.decode(graph.encode(z@lead.T), graph, lead, g.normal(size=(2,9,3)))
for a, width in zip((z,d,y),(12,2,6)):
    assert a.shape == (n,width) and a.dtype == np.float64 and np.isfinite(a).all()
print('Interface OK')
