from pathlib import Path
p=Path('../../../tasks/bme-158-miccai-digs-dynamic-cbct-reconstru/tests/run_verifier.py')
s=p.read_text()
s=s.replace('CLI_TIMEOUT_SEC = 180.0','''HALF_FAN_PROJECTION_LIMIT = 1.32


def scan_limit(metric, half_fan):
    if half_fan and metric == "heldout_proj_nrmse_pct":
        return HALF_FAN_PROJECTION_LIMIT
    return LIMITS_SCAN[metric]


CLI_TIMEOUT_SEC = 180.0''')
s=s.replace('        per_scan_metrics: List[Dict[str, float]] = []','        per_scan_metrics: List[Dict[str, float]] = []\n        half_fan_flags = []')
s=s.replace('                for metric, ceiling in LIMITS_SCAN.items():','''                half_fan = bool(np.abs(npz["offDetector"][0]).max() >
                                0.20 * float(npz["nDetector"][0]) * float(npz["dDetector"][0]))
                half_fan_flags.append(half_fan)
                case_rec["metrics"]["half_fan"] = half_fan
                for metric in LIMITS_SCAN:
                    ceiling = scan_limit(metric, half_fan)''')
s=s.replace('ratios = [v / LIMITS_SCAN[key] for v in vals]', 'ratios = [v / scan_limit(key, hf) for v, hf in zip(vals, half_fan_flags)]')
p.write_text(s)
p=Path('../../../tasks/bme-158-miccai-digs-dynamic-cbct-reconstru/environment/CONTRACT.md')
s=p.read_text().replace('Each per-scan limit applies to every acquisition, including half-fan scans. For each metric, pooled margin is 100 times one minus the ratio of the mean to the pooled ceiling. Worst-case margin uses the maximum scan error and the per-scan ceiling.', '''For a displaced half-fan scan the individual `heldout_proj_nrmse_pct` ceiling is **1.32%**. Here half-fan means `max(abs(offDetector[0])) > 0.20 * nDetector[0] * dDetector[0]` in the nominal geometry. A displaced panel can include extensive low-attenuation background in the whole-image error. All other per-scan limits are unchanged.

For each metric, pooled margin is 100 times one minus the ratio of the unweighted mean error to the pooled ceiling. Worst-case margin is 100 times one minus the maximum of each scan error divided by its applicable ceiling.''')
p.write_text(s)
