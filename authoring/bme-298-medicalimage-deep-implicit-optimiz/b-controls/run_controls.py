"""Run all wrong controls against /tests/test.sh inside the container."""
import json
import os
import shutil
import subprocess


CONTROLS = [
    ("ctrl1_nop", None, False),
    ("ctrl2_bypass", "/bcontrols/ctrl4_strong_competent.py", True),
    ("ctrl3_wrapped_tags", "/bcontrols/ctrl3_wrapped_tags.py", False),
    ("ctrl3b_marks_only", "/bcontrols/ctrl3b_marks_only.py", False),
    ("ctrl4_strong_competent", "/bcontrols/ctrl4_strong_competent.py", False),
]


def main():
    orig_ws = "/tmp/orig_ws"
    if os.path.exists(orig_ws):
        shutil.rmtree(orig_ws)
    shutil.copytree("/workspace", orig_ws)

    for name, src_py, tamper_solver in CONTROLS:
        print(f"\n================ CONTROL: {name} ================", flush=True)
        for p in ("/workspace", "/logs/verifier"):
            if os.path.exists(p):
                for entry in os.listdir(p):
                    ep = os.path.join(p, entry)
                    if os.path.isdir(ep):
                        shutil.rmtree(ep)
                    else:
                        os.remove(ep)
        for entry in os.listdir(orig_ws):
            sp = os.path.join(orig_ws, entry)
            dp = os.path.join("/workspace", entry)
            if os.path.isdir(sp):
                shutil.copytree(sp, dp)
            else:
                shutil.copy2(sp, dp)

        if src_py is not None:
            shutil.copy2(src_py, "/workspace/models/lku2d.py")
        if tamper_solver:
            with open("/workspace/solver/diffeo.py", "a", encoding="utf-8") as fh:
                fh.write("\n# tampered\n")

        subprocess.run(["/tests/test.sh"], check=True)
        d = json.load(open("/logs/verifier/results.json"))
        rew = open("/logs/verifier/reward.txt").read().strip()
        print("REWARD:", rew, "COUNTS:", d["counts"])
        print("POOLED:", d["summary"].get("pooled"))
        print(
            "ELAPSED:",
            d["summary"].get("total_elapsed_sec"),
            "s  RSS:",
            d["summary"].get("combined_peak_rss_mib"),
            "MiB",
        )
        failed_fams = {k: v for k, v in d["families"].items() if v["fail"] > 0}
        print("FAILED FAMILIES:", len(failed_fams), list(failed_fams.keys()))
        for c in d["cases"]:
            if not c["passed"] and c["family"] in (
                "integrity_and_interface",
                "discrete_physical_bounds",
                "pooled_slas",
            ):
                print("  FAIL:", c["id"], "->", c["detail"])
        regimes = d["summary"].get("regimes") or {}
        for r, vals in regimes.items():
            if vals is None:
                continue
            f_cnt = d["families"][r]["fail"]
            if f_cnt > 0:
                print(
                    f"  REGIME FAIL ({f_cnt}/5) {r:40s}: "
                    f"wall={vals['wall_mm']:.4f} area={vals['area_err']:.4f} "
                    f"strain={vals['strain_err']:.4f} tag={vals['tag_mis']:.4f} "
                    f"rough={vals['rough']:.4f} minJ={vals['min_detJ']:.3f}"
                )
            else:
                print(
                    f"  REGIME PASS (0/5) {r:40s}: "
                    f"wall={vals['wall_mm']:.4f} area={vals['area_err']:.4f} "
                    f"strain={vals['strain_err']:.4f} tag={vals['tag_mis']:.4f} "
                    f"rough={vals['rough']:.4f} minJ={vals['min_detJ']:.3f}"
                )


if __name__ == "__main__":
    main()
