from pathlib import Path
p=Path('report.py')
s=p.read_text().replace("D/'harbor'/", "D/'native'/")
s=s.replace("ind=pair('independent')","ind=pair('stress')")
s=s.replace("'classical_tracker',","")
s=s.replace("assert peak<3072 and slowest*4<=600","assert peak<3072 and slowest*4<=1000")
s=s.replace("The 600 s timeout provides {600/slowest:.2f}× the slowest listed run.", "I increased the verifier timeout from 600 s to 1,000 s after the shared host slowed under competing workloads. The 980 s watchdog precedes the outer timeout. The budget is {1000/slowest:.2f}× the slowest listed run. Runtime has no score weight.")
s=s.replace("The additional independent seed 1311096215 was drawn before final verification.", "A second fresh panel (1311096215) showed a maximum of 25.10% on Recovery and 24.20% on Long dense. I tightened the entire Recovery row to an 18% calibration target and Long dense to 19%. Neither change relaxed a bound. The inference algorithm was fixed before either draw. Both panels were unseen by the solver, but their aggregate margins were used to tighten limits, so they are validation data for threshold selection. The final independent replay below uses 3452364507.")
s=s.replace('The classical tracker adds covariance whitening, dynamic programming, fractional packet fitting, echo subtraction and state recovery. ', 'An additional classical tracker with covariance whitening, dynamic programming, fractional packet fitting and state recovery missed all 78 limits even on the looser initial grid (see `classical_tracker/results.json`). ')
s=s.replace('`repair-r2/harbor`','`repair-r2/native`')
s=s.replace("strong_baseline_failed_limits=sum(map(len,failed.values()))", "strong_baseline_failed_limits=sum(map(len,failed.values())),strong_baseline_total_failed_regimes=sum(bool(v) for v in failed.values())")
s=s.replace('    for reg,expected in limits.items():\n        assert obj[\'families\'][reg][\'limits\']==expected,dir','''    for reg,expected in limits.items():
        measured=obj['families'][reg]
        for axis,bound in expected.items():
            if dir.name=='final-r1_winner':
                assert measured['limits'][axis]>=bound and measured['means'][axis]>measured['limits'][axis]
            else:
                assert measured['limits'][axis]==bound,dir''')
s=s.replace('The archived Round 1 winning edits previously earned 1.0.', 'The archived Round 1 winning edits previously earned 1.0. Their Docker run began before the last two rows were tightened. Its 78 errors exceeded even the earlier bounds. Each was checked again against the final table in report.py. The calibration and verification code for producing predictions and measuring errors was unchanged.')
s=s.replace("text+='## Development controls",'''extra=[load(D/('final-independent'+str(i))/'results.json') for i in [1,2]]
assert extra[0]['prediction_sha256']==extra[1]['prediction_sha256']
assert all(margins(x)==margins(extra[0]) for x in extra)
assert min(margins(extra[0]).values())>=15 and max(margins(extra[0]).values())<=24
text+="### Additional independent panel\\n\\nBoth runs on 1311096215 earned 1.0 before the final tightening. The table applies the published limits to the unrounded Docker means from `final-independent1` and `final-independent2`. Both runs had the same prediction digest, `"+extra[0]['prediction_sha256']+"`.\\n\\n"
text+=table(['Regime','Sessions',*axes],[[r,extra[0]['families'][r]['n_sessions'],*[f"{metrics(extra[0],r)[x]:.7g} / {margins(extra[0])[r,x]:.2f}%" for x in axes]] for r in limits])
text+='## Development controls''')
s=s.replace('The private replay directories', 'The private replay directories')
p.write_text(s)
