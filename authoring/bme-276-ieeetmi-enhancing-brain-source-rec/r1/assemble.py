from pathlib import Path
p=Path('old.py').read_text()
p='"""Switched EEG acquisition challenge. Truth remains in the grader."""\n'+p[p.index('import ast'):]
p=p[:p.index('LIMITS =')] + Path('limits').read_text()+'\n'+p[p.index('TRANSPORT_DIRS ='):]
p=p[:p.index('BATCH_SIZE')] + Path('design').read_text() +p[p.index('def _check_static_file'):p.index('def _generate_session')]+p[p.index('def _evaluate_session_metrics'):]
p=p.replace('12 hidden sessions','eight sessions').replace('12 sessions','eight sessions').replace('12-session','eight-session').replace('12_session','eight_session').replace('5376','5120')
p=p.replace('{"name": spec["name"], "band": spec["band"], "family": spec["family"]}','{"name": spec["name"]}')
p=p[:p.index('            lim = LIMITS[band]')]+'''            add_case(sname, fam, m["hard_bounds_ok"], {
                "head": spec["head"], "metrics": {k:m[k] for k in LIMITS["pooled"]},
                "wall_sec": wmeta["sessions"].get(sname, {}).get("wall_sec"),
            })
        for band in REGIMES:
            rows = [session_metrics[s["name"]] for s in SESSION_SPECS
                    if s["band"] == band and s["name"] in session_metrics]
            if len(rows) != 2:
                add_case(band+"_limits", band, False, {"error":"incomplete pair"})
                continue
            lim = LIMITS[band]
            metrics = {k:float(np.mean([row[k] for row in rows])) for k in lim}
            ok, failures = _check_limits(metrics, lim)
            add_case(band+"_limits", band, ok, {
                "metrics":metrics, "limits":lim, "sla_failures":failures,
                "headroom_pct":{k:round(100*(1-metrics[k]/lim[k]),2) for k in lim},
            })

'''+p[p.index('        # ------------------------------------------------------------------\n        # Family 2:'):]
p=p.replace('if det_path.is_file() and s0_path.is_file():','if det_path.is_file() and s0_path.is_file() and wmeta.get("determinism_run", {}).get("ok"):')
p=p.replace('for spec in SESSION_SPECS:\n            sname = spec["name"]\n            srec = wmeta["sessions"].get(sname, {})','for sname, srec in [(s["name"], wmeta["sessions"].get(s["name"], {})) for s in SESSION_SPECS] + [("repeat", wmeta.get("determinism_run") or {})]:')
print(p)
