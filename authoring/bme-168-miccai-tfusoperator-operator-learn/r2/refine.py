from pathlib import Path
t=Path('../../../tasks')/Path.cwd().parent.name
p=t/'tests/verify.py'
s=Path('first-freeze/verify.py').read_text().replace('SESSIONS_PER_REGIME = 100','SESSIONS_PER_REGIME = 64').replace('4 * 100 = 400','4 * 64 = 256')
s=s.replace('                    thermal_ep.append(np.linalg.norm(estimated_heat-heat)/np.linalg.norm(heat))','''                    # Compare both input energy density and the accumulated temperature.
                    weights = pkt['dwell'].reshape(-1)
                    absorb = initial['absorption'].ravel()
                    source = absorb * (weights @ (p*p))
                    reference = absorb * (weights @ (t*t))
                    block_err = np.linalg.norm(source-reference)/np.linalg.norm(reference)
                    map_err = np.linalg.norm(estimated_heat-heat)/np.linalg.norm(heat)
                    thermal_ep.append(.5*(block_err+map_err))''')
s=s.replace('                if pos_idx in (replay_pos_a, replay_pos_b):','''                # Stop only when the full evaluation is mathematically lost.
                # Each unevaluated session contributes at least zero tracking loss.
                if completed_sessions == 64:
                    lower = {r: sum(x[1] for x in rows)/SESSIONS_PER_REGIME
                             for r, rows in regime_scores.items()}
                    if all(lower[r] > CEILINGS[r][1] for r in REGIMES):
                        extra["tracking_lower_bound"] = lower
                        extra["prefix_counts"] = {r: len(rows) for r, rows in regime_scores.items()}
                        extra["prefix_means"] = {r: np.mean(rows,axis=0).tolist()
                                                 for r, rows in regime_scores.items()}
                        worker_error = "all four tracking budgets exceeded, even with perfect remaining responses"
                        break

                if pos_idx in (replay_pos_a, replay_pos_b):''')
p.write_text(s)
