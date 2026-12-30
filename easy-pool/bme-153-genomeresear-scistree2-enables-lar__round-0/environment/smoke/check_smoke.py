#!/usr/bin/env python3
"""Minimal format and hard-invariant sanity check on tiny smoke fixtures only."""
import os
import sys
import json
import tempfile
import subprocess
import numpy as np


def parse_newick_binary(nwk):
    s = nwk.strip()
    if not s.endswith(";"):
        raise ValueError("Newick string must end with ';'")
    s = s[:-1]
    all_clades = set()
    stack = [[]]
    i = 0
    while i < len(s):
        ch = s[i]
        if ch == "(":
            stack.append([])
            i += 1
        elif ch == ",":
            i += 1
        elif ch == ")":
            grp = stack.pop()
            if len(grp) != 2:
                raise ValueError(f"Tree must be strictly binary; found internal node with {len(grp)} children")
            merged = grp[0] | grp[1]
            all_clades.add(merged)
            stack[-1].append(merged)
            i += 1
            while i < len(s) and s[i] not in ",);":
                i += 1
        elif ch.isspace():
            i += 1
        else:
            j = i
            while j < len(s) and s[j] not in ",);:":
                j += 1
            tok = s[i:j].strip()
            leaf = frozenset([tok])
            all_clades.add(leaf)
            stack[-1].append(leaf)
            i = j
            if i < len(s) and s[i] == ":":
                while i < len(s) and s[i] not in ",);":
                    i += 1
    if len(stack) != 1 or len(stack[0]) != 1:
        raise ValueError("Malformed Newick string")
    return stack[0][0], all_clades


def check_engine_smoke():
    engine_bin = "/workspace/src/clt_engine"
    if not os.path.isfile(engine_bin) or not os.access(engine_bin, os.X_OK):
        raise RuntimeError(f"Missing executable C++ engine: {engine_bin}")
    with tempfile.TemporaryDirectory() as td:
        in_copy = os.path.join(td, "smoke_prob.txt")
        with open("/workspace/smoke/smoke_prob.txt", "r", encoding="utf-8") as src, open(in_copy, "w", encoding="utf-8") as dst:
            dst.write(src.read())
        proc = subprocess.run(
            [engine_bin, "-v", "-r", "-T", "1", in_copy],
            stdout=sp.PIPE if False else subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )
        nwk = None
        ll = None
        for line in proc.stdout.splitlines():
            if "Constructed single cell phylogeny:" in line:
                nwk = line.split(":", 1)[1].strip()
            if "Maximum log-likelihood:" in line:
                ll = float(line.split("Maximum log-likelihood:")[1].split(",")[0].strip())
        if not nwk or ll is None:
            raise RuntimeError("Missing phylogeny or Maximum log-likelihood line in clt_engine output")
        if not nwk.endswith(";"):
            nwk += ";"
        leaves, _ = parse_newick_binary(nwk)
        expected = {f"c{i+1}" for i in range(12)}
        if leaves != expected:
            raise RuntimeError(f"Engine leaves mismatch: {leaves} vs {expected}")
        imp_path = in_copy + ".genos.imp"
        if not os.path.isfile(imp_path):
            raise RuntimeError("clt_engine did not produce .genos.imp file in -v mode")
        print(f"[PASS] C++ engine smoke: ll={ll:.4f}, leaves={len(leaves)}")


def check_pipeline_smoke():
    in_npz = "/workspace/smoke/smoke_reads.npz"
    data = np.load(in_npz, allow_pickle=False)
    cell_names = [str(x) for x in data["cell_names"].tolist()]
    site_names = [str(x) for x in data["site_names"].tolist()]
    m, n = len(site_names), len(cell_names)
    name_to_idx = {nm: i for i, nm in enumerate(cell_names)}

    with tempfile.TemporaryDirectory() as td:
        subprocess.run(
            [sys.executable, "-m", "clt_infer.cli", "--input", in_npz, "--output", td, "--threads", "1", "--seed", "0"],
            check=True,
        )
        nwk_path = os.path.join(td, "tree.nwk")
        geno_path = os.path.join(td, "genotypes.npy")
        dbl_path = os.path.join(td, "doublets.json")
        for p in [nwk_path, geno_path, dbl_path]:
            if not os.path.isfile(p):
                raise RuntimeError(f"Missing required output file: {p}")

        with open(nwk_path, "r", encoding="utf-8") as f:
            nwk = f.read().strip()
        G = np.load(geno_path)
        with open(dbl_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        if G.shape != (m, n):
            raise RuntimeError(f"genotypes.npy shape mismatch: {G.shape} vs {(m, n)}")
        if not np.all((G == 0) | (G == 1)):
            raise RuntimeError("genotypes.npy must contain only binary {0, 1} entries")
        if "doublets" not in meta or not isinstance(meta["doublets"], list):
            raise RuntimeError("doublets.json must contain a 'doublets' list")

        dbl_cells = set()
        for entry in meta["doublets"]:
            for k in ("cell", "parent1", "parent2"):
                if k not in entry:
                    raise RuntimeError(f"Missing key '{k}' in doublets entry: {entry}")
            dbl_cells.add(entry["cell"])

        sing_cells = set(cell_names) - dbl_cells
        leaves, all_clades = parse_newick_binary(nwk)
        if leaves != sing_cells:
            raise RuntimeError("tree.nwk leaves must exactly match predicted singlet cells")

        # Hard Invariant I1: exact rooted infinite-sites consistency on singlets
        sing_idx = [name_to_idx[c] for c in cell_names if c in sing_cells]
        valid_sets = all_clades | {frozenset()}
        for s in range(m):
            mut_set = frozenset(cell_names[idx] for idx in sing_idx if G[s, idx] == 1)
            if mut_set not in valid_sets:
                raise RuntimeError(f"Infinite-sites violation at site {site_names[s]}")

        # Hard Invariant I2: exact doublet parental union consistency
        for entry in meta["doublets"]:
            dc, p1, p2 = entry["cell"], entry["parent1"], entry["parent2"]
            if p1 not in sing_cells or p2 not in sing_cells or p1 == p2:
                raise RuntimeError(f"Invalid doublet parent pair: {entry}")
            expected_g = np.maximum(G[:, name_to_idx[p1]], G[:, name_to_idx[p2]])
            if not np.array_equal(G[:, name_to_idx[dc]], expected_g):
                raise RuntimeError(f"Doublet genotype union mismatch for cell {dc}")

        print(f"[PASS] Pipeline smoke: singlets={len(sing_cells)}, doublets={len(dbl_cells)}, invariants=OK")


if __name__ == "__main__":
    check_engine_smoke()
    check_pipeline_smoke()
