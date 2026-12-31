from pathlib import Path
p=Path('../../tasks')/Path.cwd().name/'tests/verifier_core.py'
s=Path('r1/pilot.py').read_text()
s=s.replace('COHORTS = 6','COHORTS = 8').replace('six cohorts','eight cohorts')
s=s.replace('2048','1856').replace('600.0','540.0').replace('600s','540s')
a=s.index('POOLED_CEILING =')
b=s.index('# Physical constants')
s=s[:a]+'''METRIC_KEYS = ("bulk", "small", "tails", "repeat", "balance")
POOLED_CEILING = dict(zip(METRIC_KEYS, (7.45, 13.15, 7.30, 8.10, 8.15)))
SITE_CEILING = {
    "motion": dict(zip(METRIC_KEYS, (6.90, 10.40, 6.00, 6.90, 7.25))),
    "response": dict(zip(METRIC_KEYS, (6.95, 14.90, 7.75, 8.15, 8.30))),
    "clearance": dict(zip(METRIC_KEYS, (7.75, 12.20, 6.90, 7.95, 7.75))),
    "compound": dict(zip(METRIC_KEYS, (8.85, 16.55, 9.20, 10.20, 10.00))),
}

'''+s[b:]
s=s.replace('SITE_CEILING[m]','SITE_CEILING[cfg.name][m]')
s=s[:s.index('                joint = float(')]+s[s.index('                for m in METRIC_KEYS:\n                    ok = s_met'):]
s=s[:s.index('                cases.append(\n                    {\n                        "name": f"{cfg.name}_joint')]+s[s.index('            if len(site_metrics) == len(SITES):'):]
s=s.replace('    site_joint: dict[str, float] = {}\n','').replace('        "site_joint": site_joint,','        "suite": SUITE,')
s=s.replace('    # Resource checks: total wall time <= 540s and peak RSS <= 3 GiB','    # Charge the sum of grader and largest child high-water marks.')
s=s.replace('    # Double net PET counts above floor','    # Scale positive net signal relative to nominal pedestal')
s=s.replace('    # Deployment smooth tissue-dependent recovery: a * c_ref * (c/c_ref)^gamma / (1 + beta*(c/c_ref - 1))','    # Smooth nonlinear tissue response on the deployment scanner')
s=s.replace('            # Import unmodified /workspace/training.py once\n            sys.path.insert(0, str(WORKSPACE))\n            import torch\n            import training as fixed_training','''            # Keep the workspace off the trusted interpreter's module search path.
            import importlib.util
            import torch
            spec = importlib.util.spec_from_file_location("fixed_training", WORKSPACE / "training.py")
            fixed_training = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(fixed_training)''')
s=s.replace('    with tempfile.TemporaryDirectory','    with tempfile.TemporaryDirectory')
s=s.replace('    except Exception as exc:\n        report = {','    except Exception as exc:\n        report = {')
p.write_text(s)
