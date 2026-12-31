from pathlib import Path
p=Path("lock.py")
s=p.read_text().replace("        return tables['SHORT_ARC_LIMITS'][k]","""        base=tables['SHORT_ARC_LIMITS'][k]
        return base*47/(m.get('nt',48)-1) if k=='tracking_mm' else base""")
s=s.replace('    scans=read(tag)','''    scans=read(tag)
    for m,n in zip(scans,exposures):
        m.setdefault("nt",n)''')
s=s.replace('keys=list(', '''exposures=[int(m.split(',')[0]) for m in Path('ortho.py').read_text().split('            nt=')[1:]]
assert len(exposures)==12
src=src.replace('half_fan, short_arc, high_lag)', 'half_fan, short_arc, high_lag, nt)')
src=src.replace('        return SHORT_ARC_LIMITS[metric]', '''+"'''"+'''
        # Mean inter-exposure interval relative to a 48-view scan.
        if metric == "tracking_mm":
            return SHORT_ARC_LIMITS[metric] * 47 / (nt - 1)
        return SHORT_ARC_LIMITS[metric]'''+"'''"+''')
src=src.replace('                case_rec["metrics"]["high_lag"] = high_lag', '''+"'''"+'''                nt = len(npz["timestamps"])
                case_rec["metrics"]["nt"] = nt
                case_rec["metrics"]["high_lag"] = high_lag'''+"'''"+''')
keys=list(''')
s=s.replace('    p.write_text(text[', '''    extra=extra.replace(f"| Short arc | `tracking_mm` | {d['tracking_mm']} |", f"| Short arc | `tracking_mm` | {d['tracking_mm']} × 47 / (N_t − 1) |")
    extra+="The short-arc tracking limit scales with the mean time between exposures relative to a 48-view scan. Use the actual number of training timestamps, including both endpoints. Do not round the result.\\n\\n"
    p.write_text(text[''')
p.write_text(s)
p=Path('verify.py')
s=p.read_text().replace('            assert doc.count(row)',"""            if name=='SHORT_ARC_LIMITS' and key=='tracking_mm':
                row=row[:-2]+' × 47 / (N_t − 1) |'
            assert doc.count(row)""").replace('                assert limit(cap,k,dict(half_fan=half_fan,short_arc=short_arc,high_lag=high))==ns[\'scan_limit\'](k,half_fan,short_arc,high)',"""                for nt in (40,44,46,48,64):
                    assert limit(cap,k,dict(half_fan=half_fan,short_arc=short_arc,high_lag=high,nt=nt))==ns['scan_limit'](k,half_fan,short_arc,high,nt)""").replace('48 protocol combinations','240 protocol combinations')
p.write_text(s)
p=Path("compare.py")
s=p.read_text().replace("    for c in records:","    from lock import exposures\n    for c,nt in zip(records,exposures):").replace("        assert m['preview_peak5']", "        m['nt']=nt\n        assert m['preview_peak5']").replace("body(Path('pilot/run_verifier.py').read_text())","body(__import__('lock').src)")
p.write_text(s)
p=Path("rescore.py")
s=p.read_text().replace("    for c in records:", "    from phantom_sim import get_12_regime_specs\n    for c,spec in zip(records,get_12_regime_specs()):\n        assert c['id']==spec.case_id").replace("m['high_lag'])","m['high_lag'],spec.nt)")
p.write_text(s)
