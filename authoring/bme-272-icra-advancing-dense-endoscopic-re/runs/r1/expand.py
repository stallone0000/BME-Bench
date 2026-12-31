from pathlib import Path
p=Path('tests/synth_endoscope.py')
s=p.read_text().replace('7 independent\nbursts each = 84','14 independent\nbursts each = 168').replace('def generate_suite(master_seed=31012721):','def _stratum(master_seed):')
s += '''

def generate_suite(master_seed=31012721):
    """Two independent draws per regime, with a single boundary battery."""
    first, boundaries = _stratum(master_seed)
    second, _ = _stratum(master_seed ^ (31012721 ^ 817249394682144388))
    for (name, group), (name2, extra) in zip(first, second):
        assert name == name2
        for burst in extra:
            burst["burst_idx"] += len(group) - (len(group)-7)
        group.extend(extra)
    return first, boundaries
'''.replace('len(group) - (len(group)-7)','len(group)')
# Do not synthesize unused boundary cases on the second draw.
s=s.replace('def _stratum(master_seed):','def _stratum(master_seed, with_boundaries=True):').replace('    b_seeds = regime_children','    if not with_boundaries:\n        return suite, []\n    b_seeds = regime_children').replace('817249394682144388))','817249394682144388), with_boundaries=False)')
p.write_text(s)
p=Path('tests/run_grader.py')
s=p.read_text().replace('84 bursts','168 bursts').replace('7 Bursts = 84','14 Bursts = 168').replace('all_84','all_168').replace('84/84','168/168')
s=s.replace('            for r_idx, (r_name, bursts)', '''            cutoff = None
            for r_idx, (r_name, bursts)''')
s=s.replace('            add_case("F02_interface_and_physical_invariants", "all_168_bursts_executed",','''                # Nonnegative errors. Even perfect remaining bursts could
                # not meet the pooled ceiling once this lower bound exceeds it.
                if 4 <= len(regime_metrics) < len(suite):
                    for k, limit in POOLED_LIMITS.items():
                        bound = sum(v[k] for v in regime_metrics.values()) / len(suite)
                        if bound > limit:
                            cutoff = f"{k} lower bound {bound:.8f} > {limit} after {r_idx+1} regimes"
                            break
                    if cutoff:
                        break
            if cutoff:
                add_case("F05_pooled_accuracy_sla", "irreversible_pooled_failure", False, cutoff)
            add_case("F02_interface_and_physical_invariants", "all_168_bursts_executed",''')
s=s.replace('len(exec_failures) == 0,\n                     "168/168 executed cleanly" if not exec_failures else "; ".join(exec_failures[:5]))','not cutoff and len(exec_failures) == 0,\n                     cutoff or ("168/168 executed cleanly" if not exec_failures else "; ".join(exec_failures[:5])))')
s=s.replace('            add_case("F06_per_regime_worst_case_sla", r_name, False, "incomplete suite")','''            if r_name in regime_metrics:
                rm = regime_metrics[r_name]
                ok = all(rm[k] <= v for k,v in REGIME_LIMITS.items())
                detail = " ".join(f"{k}={rm[k]:.6f}/{v}" for k,v in REGIME_LIMITS.items())
                add_case("F06_per_regime_worst_case_sla", r_name, ok, detail)
            else:
                add_case("F06_per_regime_worst_case_sla", r_name, False, "incomplete suite")''')
s=s.replace('(7, 4), (11, 6)', '(1, 9), (2, 12)')
p.write_text(s)
p=Path('environment/CONTRACT.md')
s=p.read_text().replace('seven independent bursts','fourteen independent bursts').replace('its seven burst errors','its fourteen burst errors').replace('No rounding precedes comparisons.', 'No rounding precedes comparisons. After four or more complete regimes the verifier can stop scoring additional regimes if the sum of completed regime means on any axis divided by 12 already exceeds its pooled maximum. Unmeasured errors cannot be negative.')
p.write_text(s)
