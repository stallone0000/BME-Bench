import os
import sys
import uuid
import multiprocessing as mp
import subprocess as sp
import numpy as np
import pandas as pd
from .treeutils import TraversalGenerator, from_newick, relabel


def get_executable_path(provided_path=None):
    if provided_path:
        return provided_path
    workspace_bin = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "src", "clt_engine")
    )
    if os.path.exists(workspace_bin):
        return workspace_bin
    return os.path.join(os.path.dirname(__file__), "bin", "clt_engine")


class CltEngine:
    """Python interface wrapping the native C++ lineage tree search engine."""

    def __init__(
        self,
        bin_path=None,
        threads=1,
        nj=False,
        spr=True,
        nni=False,
        reroot=False,
        max_iter=1000,
        verbose=True,
    ):
        self.bin_path = get_executable_path(bin_path)
        self.threads = mp.cpu_count() if threads == -1 else max(1, int(threads))
        self.nj = nj
        self.spr = spr
        self.nni = nni
        self.reroot = reroot
        assert max_iter >= 0, "max_iter must be non-negative."
        self.max_iter = max_iter
        self.verbose = verbose

    def build_cmd(self, input_path, init_tree_path=None):
        cmd = [self.bin_path, "-T", str(self.threads)]
        if self.verbose:
            cmd.append("-v")
        if self.nj:
            cmd.append("-n")
        elif self.nni:
            cmd.append("-q")
        elif self.spr:
            cmd.append("-r")
        if self.reroot and not self.nj:
            cmd.append("-u")
        if self.max_iter and not self.nj:
            cmd.extend(["-s", str(self.max_iter)])
        if init_tree_path is not None:
            cmd.extend(["-i", init_tree_path])
        cmd.append(input_path)
        return cmd

    @staticmethod
    def write_matrix(probs0, out_path=None):
        nsite, ncell = probs0.shape
        if out_path is None:
            out_path = f"/tmp/{uuid.uuid4().hex}.clt.in"
        probs_c = np.clip(probs0, 1e-5, 1.0 - 1e-5)
        with open(out_path, "w", encoding="utf-8") as out:
            out.write("HAPLOID\n")
            for i in range(nsite):
                out.write(" ".join(f"{probs_c[i, j]:.6f}" for j in range(ncell)) + "\n")
        return out_path

    def infer(self, gp, init_nwk=None, verbose=False):
        cell_names = gp.cell_names
        in_path = self.write_matrix(gp.probs)
        init_path = None
        if init_nwk is not None:
            init_path = f"/tmp/{uuid.uuid4().hex}.init.nwk"
            inv_map = {nm: str(i + 1) for i, nm in enumerate(cell_names)}
            t_in = relabel(from_newick(init_nwk), name_map=inv_map)
            with open(init_path, "w", encoding="utf-8") as fi:
                fi.write(t_in.output() + "\n")

        cmd = self.build_cmd(in_path, init_tree_path=init_path)
        try:
            proc = sp.run(cmd, stdout=sp.PIPE, stderr=sp.PIPE, text=True, check=True)
            lines = proc.stdout.strip().splitlines()
            if verbose:
                print(proc.stdout)
            nwk = None
            for line in lines:
                if self.nj and "Initial tree from noisy genotypes:" in line:
                    nwk = line.split(":", 1)[1].strip()
                if "Constructed single cell phylogeny:" in line:
                    nwk = line.split(":", 1)[1].strip()
            if nwk is None:
                raise RuntimeError(f"Could not parse tree from clt_engine output:\n{proc.stdout}")
            if not nwk.endswith(";"):
                nwk = nwk + ";"
            if cell_names:
                t = relabel(
                    from_newick(nwk),
                    name_map={str(i + 1): name for i, name in enumerate(cell_names)},
                )
                nwk = t.output()
            imp_geno, ml, tree = evaluate(gp, nwk, return_tree=True)
            return tree, imp_geno, ml
        finally:
            for p in [in_path, f"{in_path}.genos.imp", init_path]:
                if p and os.path.exists(p):
                    os.remove(p)


def evaluate(gp, nwk, return_tree=False):
    """Evaluate exact infinite-sites log-likelihood and optimal genotype calls on a rooted tree."""
    assert isinstance(nwk, str), "tree must be a Newick string."
    cell_names = gp.cell_names
    site_names = gp.site_names
    tree = relabel(
        from_newick(nwk), name_map={name: str(i) for i, name in enumerate(cell_names)}
    )
    traverser = TraversalGenerator(order="post")
    probs = np.clip(gp.probs, 1e-5, 1.0 - 1e-5)
    max_mls = np.zeros(probs.shape[0], dtype=np.float64)
    max_ml_nodes = [None] * probs.shape[0]
    g = np.log(1.0 - probs) - np.log(probs)
    for node in traverser(tree):
        if node.is_leaf():
            likelihood = g[:, int(node.name)]
        else:
            children = node.get_children()
            likelihood = np.zeros(probs.shape[0], dtype=np.float64)
            for ch in children:
                likelihood = likelihood + ch.likelihood
        for i, val in enumerate(likelihood):
            if val > max_mls[i]:
                max_mls[i] = val
                max_ml_nodes[i] = node
        node.likelihood = likelihood
    max_mls += np.log(probs).sum(axis=1)
    imputed_genotype = np.zeros_like(probs, dtype=np.int8)
    for i, ml_node in enumerate(max_ml_nodes):
        if ml_node is not None:
            ml_node.add_mutation(site_names[i])
            inds = [int(leaf.name) for leaf in ml_node.get_leaves()]
            imputed_genotype[i, inds] = 1
    tree = relabel(tree, name_map={str(i): name for i, name in enumerate(cell_names)})
    df = pd.DataFrame(imputed_genotype, index=gp.site_names, columns=gp.cell_names)
    ml_val = float(np.sum(max_mls[max_mls != -np.inf]))
    if return_tree:
        return df, ml_val, tree
    return df, ml_val
