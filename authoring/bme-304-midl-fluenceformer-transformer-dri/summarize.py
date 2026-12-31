import json, sys, ast
from pathlib import Path

path = Path(__file__).resolve().parent
src = (path.parents[1] / "tasks" / path.name / "tests" / "verify.py").read_text()
pool, worst, safety = [
    ast.literal_eval(s.split("np.array(")[1].split(")")[0])
    for s in src.splitlines()
    if " = np.array(" in s
]


def read(file):
    return json.loads(
        next(l for l in Path(file).read_text().splitlines() if l.startswith("{"))
    )


def peaks(r):
    return list(map(max, zip(*r["regimes"])))


def fails(r):
    return [
        [j + 1 for j, (v, l) in enumerate(zip(row, worst)) if v > l]
        for row in r["regimes"]
    ]


def stats(r):
    for vals, cap in zip([r["pooled"], peaks(r), r["safety"]], [pool, worst, safety]):
        print(
            " ".join("%.6f" % v for v in vals),
            "margin",
            " ".join("%.1f" % (100 - 100 * v / l) for v, l in zip(vals, cap)),
        )
    print(fails(r))


if __name__ == "__main__":
    for f in sys.argv[1:]:
        print(f)
        stats(read(f))
