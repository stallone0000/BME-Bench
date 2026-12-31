"""Quick blind calibration runner across 4 regimes."""
import sys, time
sys.path.insert(0, "/env")
sys.path.insert(0, "/ctrl")

import pipeline
from gen_proto import generate_panel, score_panel, REGIME_ORDER, LIMITS
from solvers_proto import (
    NaiveCaller, NaiveFilter,
    StrongBaselineCaller, StrongBaselineFilter,
    BayesCaller, BayesFilter,
)

def eval_solver(name, caller_cls, filter_cls, panels_by_regime):
    t0 = time.perf_counter()
    pipeline.Caller = caller_cls
    pipeline.Filter = filter_cls
    reg_means = {}
    for reg in REGIME_ORDER:
        scores = []
        for panel in panels_by_regime[reg]:
            st = pipeline.Stream(panel["whitelist"], panel["short_reads"], panel["fragment_starts"])
            outs = [st.push(b) for b in panel["batches"]]
            scores.append(score_panel(panel, outs))
        n = len(scores)
        reg_means[reg] = {k: sum(s[k] for s in scores) / n for k in ("spatial", "family", "phantom", "lost_rep", "escape")}
    pooled = {k: sum(reg_means[r][k] for r in REGIME_ORDER) / 4.0 for k in ("spatial", "family", "phantom", "lost_rep", "escape")}
    reg_means["pooled"] = pooled
    dt = time.perf_counter() - t0
    print(f"\n=== {name} ({dt:.2f}s) ===")
    fails = 0
    for r in (*REGIME_ORDER, "pooled"):
        row = []
        for k in ("spatial", "family", "phantom", "lost_rep", "escape"):
            val = reg_means[r][k]
            lim = LIMITS[r][k]
            ratio = (lim - val) / lim * 100.0
            ok = "OK" if val <= lim else "FAIL"
            if val > lim:
                fails += 1
            row.append(f"{k[:3]}={val:.4f}({ratio:+.0f}% {ok})")
        print(f"  {r:6s}: " + " | ".join(row))
    print(f"  Total failed metrics: {fails}/25")

n_per = int(sys.argv[1]) if len(sys.argv) > 1 else 6
t0 = time.perf_counter()
panels = {}
for ri, reg in enumerate(REGIME_ORDER):
    panels[reg] = [generate_panel(reg, 2026000 + ri * 100 + i) for i in range(n_per)]
print(f"Generated {n_per*4} panels in {time.perf_counter()-t0:.2f}s")
for reg in REGIME_ORDER:
    ns = [sum(len(b) for b in p["batches"]) for p in panels[reg]]
    print(f"  {reg}: avg reads={sum(ns)/len(ns):.0f}")

eval_solver("Naive/Decoupled", NaiveCaller, NaiveFilter, panels)
eval_solver("StrongBaseline", StrongBaselineCaller, StrongBaselineFilter, panels)
eval_solver("RoleB-Bayes", BayesCaller, BayesFilter, panels)
