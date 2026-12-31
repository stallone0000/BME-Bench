import json, sys, statistics

for f in sys.argv[1:]:
    data = {}
    for line in open(f):
        seed, i, s, t = json.loads(line)
        data.setdefault(seed, {}).setdefault(i[:3], []).append(s)
    for seed, d in data.items():
        print(seed, "t=", t)
        for r, ss in d.items():
            print(
                r,
                len(ss),
                *[round(statistics.mean(s[k] for s in ss), 5) for k in ss[0]],
                "max",
                *[round(max(s[k] for s in ss), 5) for k in ss[0]],
            )
