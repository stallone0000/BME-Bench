from pipeline import solve, tree, indices
import numpy as np

if __name__ == "__main__":
    raw = dict(parent=np.array([-1, 0, 1, 2, 2]), level=np.array([1, 2, 3, 4, 4]),
               transit=np.zeros((5, 2)), pool=np.array([300., 220.]),
               ray=np.broadcast_to(np.arange(40.)-20, (5,2,40)), hu=np.full((5, 2, 40), 310.), radius=np.ones((5, 2, 40))*3.,
               spacing=np.ones(5), psf=np.array([1., 1.]), noise=np.array([16., 12.]))
    d, f = solve(raw)
    print("interface OK", d.shape, f.shape, indices(tree(raw["parent"], raw["level"]), f).shape)
