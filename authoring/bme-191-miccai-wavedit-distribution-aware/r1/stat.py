import sys, collections

for p in sys.argv[1:]:
    d = collections.defaultdict(lambda: collections.defaultdict(list))
    for l in open(p):
        seed, name, i, *v = l.split()
        d[seed][name].append(list(map(float, v[:4])))
    for name in [*next(iter(d.values())), "all"]:
        v = []
        for ss in d.values():
            if name == "all":
                v.append([sum(x) / len(x) for x in zip(*sum(ss.values(), []))])
            elif name in ss:
                v.append([max(x) for x in zip(*ss[name])])
        print(
            name,
            " ".join(
                "%.3g(%.1f%%)" % (sum(x) / len(x), 100 * (max(x) / min(x) - 1)) for x in zip(*v)
            ),
        )
