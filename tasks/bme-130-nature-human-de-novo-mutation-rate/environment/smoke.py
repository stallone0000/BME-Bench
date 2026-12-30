"""Single miniature interface check."""
import numpy as np
from types import SimpleNamespace
import panel

if __name__ == '__main__':
    def fill(x, *dims):
        return np.full((3,*dims),x)

    p = SimpleNamespace(
        pos=np.array([200,780,990]), switch=np.array([[0.,0.],[.01,.02],[.02,.01]]),
        phase=np.array([[0,1],[1,1],[0,0]]), flip=fill(.02,2), error=fill(.03,2,2),
        alt=np.array([[[0,1],[1,0]],[[1,1],[0,0]],[[0,0],[1,1]]]),
        unit=fill(2), parents=np.tile([[32,40],[36,42]],(3,1,1)),
        orient=fill(.5,2),risk=fill(.05),father=fill(.6),depth=fill(25,4),
        valid=fill(True,2),decay=fill(.08,2,2),dropout=fill(.03,2,2),
        slip=fill(.02),calls=np.tile([[[32,36],[32,36]],[[40,42],[40,42]]],(3,1,1,1)),
        link=fill(.5,2),desc=fill(0,2),anchor=fill(-1,2),bridge=fill(-1,2),
        parity=fill(-1,2),tracked=np.array([0,1]),relay=fill(0.,2),
        focus=fill(-1),start=fill(0.),extend=fill(.4),paternal=fill(.5),
        peer=np.tile([[1,1],[0,0]],(3,1,1)),contrast=fill(-1,2,2),
        candidate=fill(3),mosaic=fill(.2),fraction=fill(.5),allele=fill(.5),
        recur=fill(.1),trace=fill(-1,2),
        probe=np.tile([32,40],(3,1)),reads=fill(0,2),support=fill(0,2))
    print([v.shape for v in panel.run(p)])
