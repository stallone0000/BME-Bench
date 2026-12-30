from pathlib import Path
p=Path('../../../tasks')/Path.cwd().parent.name/'tests/verify.py'
s=p.read_text()
s=s.replace('        replay_pos_b = max(i for i, (r, _) in enumerate(schedule) if r != "Oblique")','        replay_pos_b = next(i for i, (r, _) in enumerate(schedule) if r != "Oblique")')
s=s.replace('                        worker_error = "all four tracking budgets exceeded, even with perfect remaining responses"','                        extra["early_stop"] = "tracking loss already exceeds all four full budgets"')
s=s.replace('worker_error is None and completed_sessions == len(schedule)','worker_error is None and (completed_sessions == len(schedule) or "early_stop" in extra)')
s=s.replace('''                for m_idx, m_name in enumerate(METRICS):
                    cases.append({''','''                for m_idx, m_name in enumerate(METRICS):
                    if "early_stop" in extra and m_name == "tracking":
                        bound = extra["tracking_lower_bound"][reg]
                        cases.append({
                            "id": f"{fam}.tracking", "family": fam, "passed": False,
                            "lower_bound": bound, "ceiling": CEILINGS[reg][1],
                            "detail": f"minimum possible loss {bound:.7f} > {CEILINGS[reg][1]:.7f}",
                        })
                        continue
                    cases.append({''')
p.write_text(s)
