from pathlib import Path
p=Path(__file__).with_name('report.py')
s=p.read_text().replace("controls=[f'{k}/final' for k in wrong]","controls=[f'{k}/locked' for k in wrong]\nextra=['calibrated_winner/locked']").replace("*controls,*oracles", "*controls,*extra,*oracles")
s=s.replace("rows=[", """panel=int((c/'validation-panel-offset').read_text())
independent=int((c/'independent-offset').read_text())
rows=[""",1)
i=s.index("    for k,(mean,worst)")
j=s.index("    for line",i)
s=s[:i]+"""    for k,vals in d['pooled'].items():
        assert vals['threshold']==limits[k][0]
        assert vals['ceiling']==summary[run]['scores'][k]['ceiling']
"""+s[j:]
i=s.index("        if 'fresh'")
j=s.index("        assert hashlib",i)
s=s[:i]+"""        if name=='environment/CONTRACT.md' and digest==hashlib.sha256((c/'contract-at-lock.md').read_bytes()).hexdigest():
            path=c/'contract-at-lock.md'
        if name=='phantom_gen.py' and (c/run/'alt-tests').exists():
            orig=path.read_bytes()
            path=c/run/'alt-tests'/name
            if 'validation' in run:
                expected=orig.replace(b'rng = np.random.RandomState(spec.seed)\\n', f'rng = np.random.RandomState(spec.seed + {panel})\\n'.encode())
            else:
                offset=independent if 'independent' in run else fresh
                expected=orig+f'\\nfrom dataclasses import replace\\nREGIME_SPECS = [replace(s,seed=s.seed+{offset}) for s in REGIME_SPECS]\\n'.encode()
            assert path.read_bytes()==expected
"""+s[j:]
s=s.replace("Image ID and architecture were `{hashes(oracles[0])[1]}`.","The image digests are recorded per run. The first locked image was followed by a documentation-only rebuild. See `contract-clarifications.diff` for the corrections to first-exposure retention, tolerance and numeric conventions. The locked suite and measurements were unchanged.")
i=s.index('para(f"""The development')
j=s.index("table(['Directory'",i)
s=s[:i]+'''para(f"""Development uses seeds 101–112. The `reseeded` run changes every seed by {fresh}, affecting anatomy, motion, panel flex, gain, noise, defects and probe sampling. This set informed the distinction between full-fan and displaced volume ceilings. The earlier offset 87239 was used during preliminary calibration. The paired `validation` acquisition uses previously unseen detector seeds with offset {panel}, while fixing the patients and respiratory traces. The additional `independent` set changes all seeds by {independent}. Both new offsets were generated after the six quality gates were set. The private copies change only the corresponding seed expressions. The report script checks those diffs and the input hashes.""")
''' +s[j:]
s=s.replace(" for r in controls])"," for r in controls+extra])").replace('Each worst value is the maximum across the 12 individual scans.', 'Each worst value corresponds to the largest error-to-ceiling ratio across the 12 scans. The raw maximum is also in the receipts. Displaced detectors reduce lateral coverage, so the volume ceiling is 2.10 in half-fan geometry and 1.86 otherwise.')
s=s.replace('limits[k][1],f"', 'v["ceiling"],f"')
s=s.replace('For validation append the argument `{fresh}`.', 'For full reseeding append the argument `{independent}` or `{fresh}`. Use `paired.sh oracle NEW_LABEL {panel}` in the same directory for the paired acquisition.')
p.write_text(s)
