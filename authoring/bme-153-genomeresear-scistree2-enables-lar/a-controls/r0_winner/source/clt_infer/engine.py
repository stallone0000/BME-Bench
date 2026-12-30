import os
import uuid
import tempfile
from pathlib import Path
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
        if out_path is None:
            out_path = f"/tmp/{uuid.uuid4().hex}.clt.in"
        probs_c = np.clip(probs0, 1e-5, 1.0 - 1e-5)
        with open(out_path, "w", encoding="utf-8") as out:
            out.write("HAPLOID\n")
            np.savetxt(out, probs_c, fmt="%.10f")
        return out_path

    def infer_matrix(self, probs0, init_nwk=None, verbose=False):
        """Return the indexed Newick, native genotype calls and native likelihood."""
        with tempfile.TemporaryDirectory(prefix="clt-") as directory:
            input_path = self.write_matrix(probs0, str(Path(directory) / "probabilities.txt"))
            init_path = None
            if init_nwk is not None:
                init_path = Path(directory) / "initial.nwk"
                init_path.write_text(init_nwk + "\n", encoding="utf-8")
            cmd = self.build_cmd(input_path, init_tree_path=init_path)
            if "-v" not in cmd:
                cmd.insert(1, "-v")
            proc = sp.run(cmd, capture_output=True, text=True)
            if proc.returncode:
                raise RuntimeError(f"clt_engine failed ({proc.returncode}):\n{proc.stdout}{proc.stderr}")
            if verbose:
                print(proc.stdout, end="")
            fields = dict(line.split(": ", 1) for line in proc.stdout.splitlines() if ": " in line)
            nwk = fields["Constructed single cell phylogeny"].rstrip(";") + ";"
            score = float(fields["Maximum log-likelihood"])
            with open(input_path + ".genos.imp", encoding="utf-8") as calls:
                rows = [np.fromstring(line.split("\t", 1)[1], dtype=np.int8, sep=" ")
                        for line in calls]
            genotypes = np.stack(rows)
            if genotypes.shape != probs0.shape:
                raise RuntimeError("clt_engine returned an invalid genotype matrix shape")
            return nwk, genotypes, score

    def infer(self, gp, init_nwk=None, verbose=False):
        cell_names = gp.cell_names
        if init_nwk is not None:
            inv_map = {nm: str(i + 1) for i, nm in enumerate(cell_names)}
            init_nwk = relabel(from_newick(init_nwk), name_map=inv_map).output()
        nwk, _, _ = self.infer_matrix(gp.probs, init_nwk, verbose)
        tree = relabel(from_newick(nwk),
                       name_map={str(i + 1): name for i, name in enumerate(cell_names)})
        imp_geno, ml, tree = evaluate(gp, tree.output(), return_tree=True)
        return tree, imp_geno, ml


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
