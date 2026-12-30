import sys, statistics
from collections import defaultdict


def read(path):
    cases = defaultdict(lambda: defaultdict(list))
    for line in open(path):
        seed, reg, i, *values = line.split()
        cases[seed][reg].append(list(map(float, values[:5])))
    results = defaultdict(list)
    for s1, s2 in zip(*[iter(cases.values())] * 2):
        pooled = []
        for name in s1:
            rows = s1[name] + s2[name]
            if len(rows) != 6:
                continue
            results[name].append(list(map(max, zip(*rows))))
            pooled += rows
        if len(pooled) == 36:
            results["pooled"].append(list(map(statistics.mean, zip(*pooled))))
    return results


if __name__ == "__main__":
    for path in sys.argv[1:]:
        print(path)
        for reg, rows in read(path).items():
            print(
                reg,
                " ".join(
                    "%.4g (%.2f%%)" % (statistics.mean(a), 100 * (max(a) / min(a) - 1))
                    for a in zip(*rows)
                ),
            )
