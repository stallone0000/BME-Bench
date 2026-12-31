"""Summarize every registered center, recording full-precision individual panels too."""

from pathlib import Path
import json, re, ast

root = Path(__file__).resolve().parent


def summarize(run, names, d, caps, manifest):
    base = root / "release"
    assert json.loads((base / "frozen.json").read_text()) == manifest["files"]
    panels = []
    seeds = []
    for i in (1, 2, 3):
        gp = base / str(i) / "generator.py"
        seeds.append(
            next(
                ast.literal_eval(n.value)
                for n in ast.parse(gp.read_text()).body
                if isinstance(n, ast.Assign) and n.targets[0].id == "REGIME_SEED_BASE"
            )
        )
        for p in gp.parent.iterdir():
            normalize = lambda path: re.sub(
                "REGIME_SEED_BASE = .*?\n}", "", path.read_text(), flags=re.S
            )
            assert normalize(p) == normalize(
                root.parents[1].parents[1]
                / "tasks"
                / root.parents[1].name
                / "tests"
                / p.name
            )
        trials = []
        for j in (1, 2):
            k = f"release{i}-{j}"
            names.append(k)
            d[k] = run(k)
            trials.append(d[k]["metrics"])
            assert d[k]["counts"]["pass"] == 38 and d[k]["reward"] == 1.0
        assert trials[0] == trials[1]
        panels.append(trials[0])
    earlier = [
        next(
            ast.literal_eval(n.value)
            for n in ast.parse(
                (root / phase / str(i) / "generator.py").read_text()
            ).body
            if isinstance(n, ast.Assign) and n.targets[0].id == "REGIME_SEED_BASE"
        )
        for phase in ("registered", "final-holdout")
        for i in (1, 2, 3)
    ]
    assert (
        len(
            {
                b + 97 * i + 13
                for block in manifest["bases"] + earlier + seeds
                for b in block.values()
                for i in range(8)
            }
        )
        == 384
    )
    mean = {
        r: {k: sum(p[r][k] for p in panels) / len(panels) for k in caps[r]}
        for r in caps
    }
    return mean, seeds
