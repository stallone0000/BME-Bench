"""Run against the installed solution in a disposable task container."""
import itertools
import math

from fedrad.nnunet_pipeline.dice_evaluation import compute_multi_site_ranking as rank


def check(metric, values, expected):
    labels = tuple("ABCD"[:len(values)])
    want = dict(zip(labels, expected))
    for order in itertools.permutations(range(len(labels))):
        site = {labels[i]: {metric: values[i]} for i in order}
        actual = rank({"site": site}, (metric,))
        assert actual == want, (metric, site, actual, want)


assert rank({}) == {}
for metric in ("dsc", "nsd", "hsd", "nave"):
    direction = 1 if metric in ("hsd", "nave") else -1
    check(metric, [0], [1])
    check(metric, [0, 0, 0], [2, 2, 2])
    check(metric, [0, 1e-12], [1.5, 1.5])
    check(metric, [0, math.nextafter(1e-12, math.inf)], [1, 2] if direction == 1 else [2, 1])
    check(metric, [0, 8e-13, 16e-13], [1.5, 1.5, 3] if direction == 1 else [3, 1.5, 1.5])
    check(metric, [.1, .3, .3 + 4e-13, .7], [1, 2.5, 2.5, 4] if direction == 1 else [4, 2.5, 2.5, 1])
print("Ranking boundary, chain, tie direction and permutation checks passed")
