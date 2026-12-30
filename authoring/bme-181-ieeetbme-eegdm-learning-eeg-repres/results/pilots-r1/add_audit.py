from pathlib import Path
p=Path('run_verifier.py')
s=p.read_text()
start=s.index('        # Families 3, 4, 5, 6:')
s=s[:start]+'''        # Independent calibration against exhaustive posterior moments.
        from audit import calibration, reference
        for n,t in [(4,705),(6,570),(7,860)]:
            try:
                spec,_ = build_regime_spec(edge_rng,n,P=n)
                calibration(spec,edge_rng)
                y,x,_ = sample_record(edge_rng,spec,process,t,P=n)
                code = call_encode(spec,y)
                ok_c,msg = check_code_array(code,n)
                eps,(S,L,H) = call_condition(spec,code,x,t)
                ok,zm,why = check_prediction_hard(spec,process,reverse,x,t,eps,S,L,H)
                if not ok or not ok_c:
                    raise ValueError(msg+" "+why)
                ref = reference(spec,y,x,process.alphas_cumprod[t])
                err = [float(abs(u-v).max()) for u,v in zip((zm[1],S,L,H),ref)]
                record_case("F08_calibration",f"P{n}",max(err)<=2e-5,f"m S L H {err}")
            except Exception as exc:
                record_case("F08_calibration",f"P{n}",False,str(exc))
        # ------------------------------------------------------------------
'''+s[start:]
p.write_text(s)
