"""Check Docker evidence, the public SLA table and the frozen review fixtures."""

from pathlib import Path
from hashlib import sha256
import ast
import json
import re
import math
from statistics import mean

a = Path(__file__).resolve().parent
t = a.parents[1] / "tasks" / a.name
evidence = a / "repair"
seed = int((evidence / "stress-seed.txt").read_text())
runs = ["dev1", "dev2", "holdout1", "holdout2"]
controls = [
    "nop",
    "standalone_bypass",
    "decoupled_or_static",
    "strong_competent_baseline",
]
axes = ["drive", "threshold", "miss", "false", "curve"]
costs = ["drive", "threshold", "miss_prio", "false_prio", "curve"]


def read(name):
    return json.loads((evidence / (name + ".json")).read_text())


def peak(name):
    log = (evidence / (name + ".log")).read_text()
    return int(re.search(r"^peak (\d+)$", log, re.M)[1]) / 2**20


def limits(source):
    return ast.literal_eval(re.search(r"LIMITS = (\{.*?\})", source, re.S)[1])


hp = (t / "tests/hidden_phantoms.py").read_text()
old = (evidence / "b-original/hidden_phantoms.py").read_text()
lim = limits(hp)


def violations(regime):
    return [k for k, c in zip(axes, costs) if regime[c] > lim[k + "_worst"]]


def audit():
    assert (
        sha256(old.encode()).hexdigest()
        == "ef149bc20364c81da544120434d0919a22387fae292df319c0e008cc16dadab3"
    )
    assert re.sub(r"LIMITS = \{.*?\}", "", old, flags=re.S) == re.sub(
        r"LIMITS = \{.*?\}", "", hp, flags=re.S
    )
    assert all(lim[k] <= v for k, v in limits(old).items())
    for file, expected in [
        (
            "verifier.py",
            "8a895d5142c3afecaf2be366e1d87ffb9655134489a1de11ceadee9750804f30",
        ),
        ("test.sh", "8d4628deae61b4b21cf07d6b8d298d3aefb67d3c04c4d4a5d7575dbbaf0e1686"),
    ]:
        content = (t / "tests" / file).read_bytes()
        if file == "verifier.py":
            content = content.replace(b"n_preps = 12", b"n_preps = 6").replace(
                b"12-regime x 12-preparation", b"12-regime x 6-preparation"
            )
        assert sha256(content).hexdigest() == expected
    public = (t / "environment/CONTRACT.md").read_text()
    for k in axes:
        row = next(
            x for x in public.splitlines() if x.startswith("| " + k.capitalize() + " |")
        )
        assert list(map(float, re.findall(r"0\.\d+", row))) == [
            lim[k + "_pooled"],
            lim[k + "_worst"],
        ]
    assert seed == int(
        json.loads((a / "seed_spec.json").read_text())["head_sha"][:8], 16
    )
    for row in (evidence / "release.sha256").read_text().splitlines():
        digest, filename = row.split(maxsplit=1)
        assert sha256(Path(filename).read_bytes()).hexdigest() == digest
    assert read("original")["counts"]["pass"] == 105
    assert (
        read("original")["metrics"]["aggregate"]
        == read("six/dev1")["metrics"]["aggregate"]
    )
    assert read("original")["metrics"]["limits"] == limits(old)
    assert "12 hidden regimes with twelve" in public
    assert int((evidence / "independent-seed.txt").read_text()) == int(
        sha256((a / "seed_spec.json").read_bytes()).hexdigest()[:8], 16
    )
    previous = {
        (c["family"], c["name"]): c
        for c in read("original")["cases"]
        if c["name"].startswith("prep_")
    }
    current = {
        (c["family"], c["name"]): c
        for c in read("dev1")["cases"]
        if c["name"].startswith("prep_")
    }
    assert len(previous) == 72 and len(current) == 144
    assert all(current[k] == v for k, v in previous.items())
    for run in runs + controls:
        data = read(run)
        assert data["reward"] == float(run in runs)
        assert peak(run) < 3072
        if run in runs:
            assert data["counts"]["pass"] == 177 and data["elapsed_sec"] < 120
        if not data["metrics"]:
            assert run in controls[:2]
            assert any(
                c["family"] == "contract_and_anti_bypass" and not c["passed"]
                for c in data["cases"]
            )
            print(run, data["counts"])
            continue
        metrics = data["metrics"]
        assert lim == metrics["limits"]
        regimes = metrics["regimes"]
        assert len(regimes) == 12
        observed = metrics["aggregate"]
        for k, c in zip(axes, costs):
            assert math.isclose(
                mean(row[k] for row in regimes), observed[k + "_pooled"], abs_tol=1e-15
            )
            assert max(row[c] for row in regimes) == observed[k + "_worst"]
        margins = [100 * (1 - observed[k] / lim[k]) for k in lim]
        failed = [len(violations(row)) for row in regimes]
        print(
            run,
            data["counts"],
            "per-regime violations",
            failed,
            "margins",
            [round(x, 3) for x in margins],
        )
        if run in runs:
            outside = {k: v for k, v in zip(lim, margins) if not 15 <= v <= 24}
            if outside:
                print("Headroom outside authoring target", outside)
            assert (
                sum(
                    15 <= m <= 24 for k, m in zip(lim, margins) if k.endswith("_pooled")
                )
                == 5
            )
        if run == controls[-1]:
            assert sum(n >= 2 for n in failed) >= 4
    for group in ("dev", "holdout"):
        first, second = (read(group + n)["metrics"] for n in ("1", "2"))
        assert (
            first["regimes"] == second["regimes"]
            and first["aggregate"] == second["aggregate"]
        )
    print("Evidence, dual locks, control failures and replay consistency verified")


if __name__ == "__main__":
    audit()
