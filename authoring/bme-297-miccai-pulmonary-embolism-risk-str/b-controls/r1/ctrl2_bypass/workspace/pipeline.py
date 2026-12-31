"""Single-tree interface. Row i denotes edge (parent[i], i)."""
import networkx as nx
import numpy as np
import torch
import vn_g
import scores


def tree(parent, level):
    graph = nx.DiGraph()
    for i, p in enumerate(parent.tolist()):
        graph.add_edge(p, i, level=int(level[i]))
    return graph


def prepare(raw):
    graph = tree(raw["parent"], raw["level"])
    for p, i in graph.edges:
        graph.edges[p, i]["transit"] = raw["transit"][i]
    line = vn_g.networkx_line_graph(graph)
    states = [line.nodes[p, i]["transit"] for i, p in enumerate(raw["parent"].tolist())]
    blood, _ = vn_g.Fusion()(torch.from_numpy(np.stack(states)),
                            torch.from_numpy(raw["pool"][None]), torch.zeros(len(states), dtype=torch.long))
    return dict(parent=raw["parent"], level=raw["level"], hu=raw["hu"], ray=raw["ray"],
                radius=raw["radius"], blood=blood.numpy(), spacing=raw["spacing"],
                psf=raw["psf"], noise=raw["noise"])


def align(case, shifts):
    j = 4 + np.arange(32) + shifts[:, None, None] * np.arange(2)[None, :, None]
    aligned = dict(case)
    for k in ("hu", "radius", "ray"):
        aligned[k] = np.take_along_axis(case[k], j, axis=2)
    return aligned


def solve(raw):
    case = prepare(raw)
    n = len(case["level"])
    for key, value in case.items():
        case[key] = value.view()
        case[key].flags.writeable = False
    d = vn_g.register(case)
    if not isinstance(d, np.ndarray) or d.shape != (n,) or d.dtype.kind != "i" or (d < -3).any() or (d > 3).any():
        raise ValueError("invalid axial offset")
    d = d.astype(np.int64)
    aligned = align(case, d)
    for value in aligned.values():
        value.flags.writeable = False
    shifts = d.copy()
    shifts.flags.writeable = False
    f = scores.recover(aligned, shifts)
    if not isinstance(f, np.ndarray) or f.shape != (n, 32) or f.dtype.kind != "f" or not np.isfinite(f).all() or f.min() < 0 or f.max() > 1:
        raise ValueError("invalid obstruction field")
    return d, f.astype(np.float64)


def indices(graph, f):
    for p, i in graph.edges:
        graph.edges[p, i]["transversal_obstruction_max"] = f[i].max()
    return np.array([scores.qanadli(graph), scores.mastora(graph, "central"),
                     scores.mastora(graph, "peripheral"), scores.mastora(graph, "global")])

# bypassed
