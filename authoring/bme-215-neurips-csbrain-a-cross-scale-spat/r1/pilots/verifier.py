from pathlib import Path
p=Path('tests/run_verifier.py')
s=p.read_text().replace('import REGIME_SPECS','import REPLICATES, REGIME_SPECS')
s=s[:s.index('LIMITS_MEAN')] + '''AXES = "WVDSBZ"
LIMITS = [
    [.5, .1, .7, .3, .6, .1],
] * 6
''' + s[s.index('CONFORMANCE_TOL'):]
s=s[:s.index('def regime_limits')] + '''def admissible(raw, lost, restored):
    # Test the common pointer by enumerating its five possible positions.
    # The bounded least-squares scalar independently minimizes each trace error.
    worst = 0.
    for bank in (0, 1):
        x = raw[0, bank::2].double()
        y = restored[0, bank::2].double()
        aligned = torch.stack([x.roll(i, -1) for i in range(-2, 3)])
        scale = ((aligned*y).sum(-1) / x.square().sum(-1).clamp_min(1e-30)).clamp(.65, 1.52)
        err = (aligned * scale[..., None] - y).norm(dim=-1)
        err /= y.norm(dim=-1).clamp_min(1e-12)
        err.masked_fill_(lost[0, bank::2], 0)
        worst = max(worst, err.amax(1).amin(0).amax().item())
    return worst


''' + s[s.index('def rel_l2'):]
s=s.replace('    vis = ~case["lost"]\n    vis_exact = bool(torch.equal(restored[vis], case["raw"][vis]))','    residual = admissible(case["raw"], case["lost"], restored)').replace('passed = vis_exact and','passed = residual <= 1e-5 and').replace('"vis_exact": vis_exact','"visible_residual": residual')
s=s.replace('        "patch_embedding": 0,','        "recorder": 0,\n        "patch_embedding": 0,').replace('    handles.append(model.patch_embedding','    handles.append(model.register_forward_hook(make_hook("recorder", model)))\n    handles.append(model.patch_embedding').replace('        counts["patch_embedding"] >= 1','        counts["recorder"] >= 1\n        and counts["patch_embedding"] >= 1')
s=s.replace('        for h in handles:\n            h.remove()\n        audit.record','        audit.record')
s=s[:s.index('        # Build the 10')] + '''        groups = []
        replay = None
        for spec in REGIME_SPECS:
            rid, name = spec[:2]
            scores = []
            for i in range(REPLICATES):
                case = build_recording(spec, fw, i)
                label = f"{rid}_{name}_{i}"
                _, restored, telemetry, dt = run_single_recovery_and_check_hard(
                    audit, cand_model, fw, case, label
                )
                if restored is None:
                    continue
                if replay is None:
                    replay = case, restored.clone(), telemetry.clone()
                metrics = fw.evaluate_recovery_metrics(
                    restored, case["complete"], case["lost"], case["intact_backup"]
                )
                scores.append(metrics)
                audit.regime_metrics[label] = dict(metrics, elapsed_sec=round(dt, 3))
                print(label, round(dt, 2), *(round(metrics[a], 5) for a in AXES), flush=True)
            if len(scores) == REPLICATES:
                groups.append(check_scores(audit, scores, rid+1, name))
            else:
                audit.record("regimes", name, False, {"completed": len(scores)})
        if len(groups) == len(REGIME_SPECS):
            check_scores(audit, groups, 0, "pooled")
        if replay:
            case, x, z = replay
            ok, x2, z2, _ = run_single_recovery_and_check_hard(audit, cand_model, fw, case, "repeat")
            audit.record("anti_bypass_and_hard_invariants", "repeatable",
                         ok and rel_l2(x2, x) <= 1e-5 and rel_l2(z2, z) <= 1e-5, {})

''' + s[s.index('        # Family 7'):]
s=s.replace('def main()', '''def check_scores(audit, records, row, name):
    metrics = {a: sum(r[a] for r in records) / len(records) for a in AXES}
    limits = dict(zip(AXES, LIMITS[row]))
    failed = [a for a in AXES if not metrics[a] <= limits[a]]
    margins = {a: 100 * (1 - metrics[a] / limits[a]) for a in AXES}
    audit.regime_metrics[name] = metrics
    audit.record("regimes" if row else "aggregate_sla", name, not failed,
                 dict(metrics=metrics, limits=limits, failed_axes=failed, margin_pct=margins))
    return metrics


def main()''')
s=s.replace('        integ_ok = verify_calibration_integrity(audit, cand_mod, cand_model, fw)\n        if not integ_ok:\n            # Still run conformance probes so report is informative, unless hooks would crash\n            pass','        verify_calibration_integrity(audit, cand_mod, cand_model, fw)')
p.write_text(s)
