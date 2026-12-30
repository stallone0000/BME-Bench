import json, sys

for fn in sys.argv[1:]:
    r = json.load(open(fn))
    print(
        fn,
        r["counts"],
        r.get("verifier_total_sec"),
        r["families"].get("runtime_and_resources"),
    )
    for k, m in r.get("metrics", {}).items():
        print(
            "%13s %.5f %.5f  %5.2f %5.2f  %s"
            % (
                k,
                m["pooled"],
                m["worst"],
                m["pooled_headroom_pct"],
                m["worst_headroom_pct"],
                m["worst_regime"],
            )
        )
    if not r.get("metrics"):
        print(str(r)[-1200:])
