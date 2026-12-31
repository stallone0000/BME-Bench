import json
d = json.load(open("/logs/verifier/results.json"))
print("REWARD:", open("/logs/verifier/reward.txt").read().strip(), "COUNTS:", d["counts"])
print("POOLED:", d["summary"].get("pooled"))
print("ELAPSED:", d["summary"].get("total_elapsed_sec"), "s  RSS:", d["summary"].get("combined_peak_rss_mib"), "MiB")
for c in d["cases"]:
    if not c["passed"] and c["family"] in ("integrity_and_interface", "discrete_physical_bounds", "pooled_slas"):
        print("  FAIL:", c["id"], "->", c["detail"])
for r, vals in (d["summary"].get("regimes") or {}).items():
    if vals is None:
        continue
    f_cnt = d["families"][r]["fail"]
    tag = "FAIL" if f_cnt else "PASS"
    print(
        f"  {tag} ({f_cnt}/5) {r:42s}: "
        f"wall={vals['wall_mm']:.4f} area={vals['area_err']:.4f} "
        f"strain={vals['strain_err']:.4f} tag={vals['tag_mis']:.4f} "
        f"rough={vals['rough']:.4f} minJ={vals['min_detJ']:.3f}"
    )
