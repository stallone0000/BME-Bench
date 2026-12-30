from pathlib import Path
rows="""| Coordinate X | 0.04 | 0.1415 | 0.1285 | 0.1450 | 0.1455 | 0.1530 |
| Type Y | 0.1 | 0.1630 | 0.1560 | 0.1660 | 0.1660 | 0.1710 |
| Bond B | 0.025 | 0.1710 | 0.1660 | 0.1730 | 0.1730 | 0.1790 |
| Contact R | 0.015 | 0.1545 | 0.1450 | 0.1580 | 0.1570 | 0.1650 |
| First contact F | 0.003 | 0.0845 | 0.0855 | 0.0850 | 0.0725 | 0.0975 |"""
p=Path("environment/CONTRACT.md")
s=p.read_text().replace("LIMITS",rows).replace("Both must finish successfully","All work must finish successfully").replace("These are sampling rates, not per-scan quotas.","Realized counts fluctuate from scan to scan.").replace("Keep the entire original byte prefix","Keep the entire original byte prefix").replace("These sources are digest checked.","The prefix, bridge.py and common.py are digest checked. The verifier checks argument names and order.")
p.write_text(s)
r=[line.split('|')[3:8] for line in rows.splitlines()]
ds=['dict('+', '.join(k+'='+v.strip() for k,v in zip('XYBRF',col))+')' for col in zip(*r)]
p=Path('tests/grade.py')
s=p.read_text()
s=s[:s.index('CEILINGS_POOLED =')]+'CEILINGS_POOLED = '+ds[0]+'\nCEILINGS_REGIME = [\n    '+',\n    '.join(ds[1:])+',\n]\n\n'+s[s.index('MAX_NPY_BYTES ='):]
s=s.replace('                dm = float(','''                _, _, scan, clean = shuffled_items[main_idx]
                ref = compute_exact_reference(lib, dict(scan,obs=clean[0],simplex=clean[1]))
                valid, msg, _ = verify_case_hard_and_score(scan, o_rep, *ref)
                if not valid:
                    mismatches.append(f"{cname} replay: {msg}")
                    continue
                dm = float(''')
s=s.replace('    all_passed =','    record_case(f8, "overall_time_budget", results["metrics"]["total_verifier_sec"] <= 600.)\n    all_passed =')
s=s.replace('all_passed = (results["counts"]["total"] > 0)','all_passed = (results["counts"]["total"] > 0)')
s=s.replace('f"name=', 'f"name=')
p.write_text(s)
