from audit import *


def combine(group):
    orig = read("six/" + group + "1")["metrics"]["regimes"]
    other = read("six/extra-" + group)["metrics"]["regimes"]
    rows = [
        {k: (x[k] + y[k]) / 2 for k in x if k != "name"} for x, y in zip(orig, other)
    ]
    agg = {}
    for k, c in zip(axes, costs):
        agg[k + "_pooled"] = mean(row[k] for row in rows)
        agg[k + "_worst"] = max(row[c] for row in rows)
    return agg


if __name__ == "__main__":
    ds = {}
    for name in ["dev", "stress", "fresh", "blind"]:
        try:
            ds[name] = combine(name)
        except (FileNotFoundError, json.JSONDecodeError):
            pass
    if ds:
        print(list(ds))
        for k, l in lim.items():
            vals = [d[k] for d in ds.values()]
            print(
                k,
                [round(v, 7) for v in vals],
                "target interval",
                round(max(vals) / 0.85, 7),
                round(min(vals) / 0.76, 7),
            )
