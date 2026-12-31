from pathlib import Path
p=Path("tests/workloads.py")
s=p.read_text()
s=s.replace("def _make_lead_field_safe", """def _routes(rng, C, M):
    # The uninterrupted bank shares an electrode subtree across profiles.
    # Each fallback program selects a fresh set of distal inputs.
    primary = _build_tree_leads(rng, C, M)
    fixed = np.flatnonzero(primary[:M//2].any(0))
    available = np.setdiff1d(np.arange(C), fixed)
    trees = [primary]
    for _ in range(2):
        tree = primary.copy()
        pool = list(fixed)
        for row, u in enumerate(rng.choice(available, M-M//2, replace=False), M//2):
            v = rng.choice(pool)
            pool.append(u)
            tree[row] = 0
            tree[row, u], tree[row, v] = rng.permutation([1., -1.])
        trees.append(tree)
    return np.stack(trees)


def _make_lead_field_safe""").replace("np.stack([_build_tree_leads(rng, C, M) for _ in range(3)])","_routes(rng, C, M)")
s=s.replace("coupling = rng.normal(size=(3, C))","coupling = rng.normal(size=(1, C)) + .025*rng.normal(size=(3, C))")
s=s.replace("alpha**2.8, alpha**.36","alpha**1.18, alpha**.84").replace("g=(7, 8)", "g=(6, 7)")
p.write_text(s)
p=Path('solution/inference.py')
p.write_text(p.read_text().replace('1., 2.8, .36','1., 1.18, .84'))
