import sys, json

for name in sys.argv[1:]:
    d = json.load(open("repair/" + name + ".json"))
    for fam, v in d["families"].items():
        if "regime_means" in v:
            print(fam[:3], *(f"{v:.4f}" for v in v["regime_means"].values()))
    for m in d["cases"]:
        if "metrics" in m and (
            m["metrics"]["vessel_density"] > 0.04
            or m["metrics"]["anatomy_rmse"] > 0.19
            or m["metrics"]["distal_enhancement"] > 0.075
        ):
            print(m["name"], *(f"{v:.4f}" for v in m["metrics"].values()))
