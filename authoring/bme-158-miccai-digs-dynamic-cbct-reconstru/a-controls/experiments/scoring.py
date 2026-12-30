from pathlib import Path
p=Path("tests/run_verifier.py")
s=p.read_text().replace('including half-fan & preview_peak5 rules','including five-view peak error')
s=s.replace('        per_scan_ceilings_preview: List[float] = []\n        per_scan_ceilings_vol: List[float] = []\n','').replace('        scan02_npz_for_iso = None\n','')
i=s.index('                # Per-scan ceiling checks')
j=s.index('                case_rec["passed"]',i)
s=s[:i]+'''                per_scan_metrics.append(scan_scores)
                for metric, ceiling in LIMITS_SCAN.items():
                    value = scan_scores[metric]
                    case_rec["checks"][f"sla_{metric}"] = math.isfinite(value) and value <= ceiling
''' + s[j:]
i=s.index('                if key == "vol_rmse_e3"')
j=s.index('                worst_margins[key]',i)
s=s[:i]+'''                ratios = [v / LIMITS_SCAN[key] for v in vals]
''' + s[j:]
s=s.replace('                case_rec["metrics"]["mean_clean_line"] = gt["mean_clean_line"]\n','')
s=s.replace('                # 2. Write scan', '''                # A failed live exposure window is irreversible. Score all streams,
                # withholding offline data for rejected scans.
                case_rec["checks"]["sla_preview_peak5"] = (
                    math.isfinite(preview_peak5) and preview_peak5 <= LIMITS_SCAN["preview_peak5"]
                )
                if not case_rec["checks"]["sla_preview_peak5"]:
                    raise ValueError("Live five-view error exceeds ceiling before reconstruction")

                # 2. Write scan''')
s=s.replace('    "vol_rmse_e3": 1.80,  # 2.10 for displaced half-fan\n    "vol_rmse_e3_halffan": 2.10,','    "vol_rmse_e3": 1.80,').replace('    "preview_peak5_floor": 0.02442,\n    "preview_peak5_rel": 0.0222,','    "preview_peak5": 0.02442,')
s=s.replace('    if len(per_scan_metrics) == len(specs):','    if len(per_scan_metrics) == len(specs):')
s=s.replace('            pooled_case["error"] = f"Only', '''            live_errors = [c["metrics"]["preview_peak5"] for c in results_cases
                           if "preview_peak5" in c.get("metrics", {})]
            if len(live_errors) == len(specs):
                live_mean = float(np.mean(live_errors))
                pooled_case["metrics"]["pooled_means"] = {"preview_peak5": live_mean}
                pooled_case["checks"]["pooled_preview_peak5"] = live_mean <= LIMITS_MEAN["preview_peak5"]
            pooled_case["error"] = f"Only''')
s=s.replace('        eval_peak_cuda_bytes = int(torch.cuda.max_memory_allocated())','        eval_peak_cuda_bytes = int(torch.cuda.max_memory_allocated())')
s=s.replace('                torch.cuda.empty_cache()\n                eval_peak_cuda_bytes = max(eval_peak_cuda_bytes, int(torch.cuda.max_memory_allocated()))\n                torch.cuda.reset_peak_memory_stats()','                torch.cuda.empty_cache()')
s=s.replace('                torch.cuda.reset_peak_memory_stats()\n','')
s=s.replace('                print(json.dumps(case_rec), flush=True)','                print(json.dumps(case_rec), flush=True)')
p.write_text(s)
p=Path('tests/phantom_sim.py')
s=p.read_text()
i=s.index('    is_halffan = bool(')
j=s.index('    gt_payload =',i)
s=s[:i]+s[j:]
s=s.replace('        "is_halffan": is_halffan,\n','').replace('        "mean_clean_line": float(np.mean(P_clean_train)),\n','')
p.write_text(s)
