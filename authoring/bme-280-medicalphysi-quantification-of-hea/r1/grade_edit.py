from pathlib import Path
p=Path('tests/grader.py')
s=p.read_text().replace('Blind independent hidden verifier and grader for bme-280.', 'Streaming phantom evaluation.').replace('from generator import REGIME_SPECS','from generator import COURSES_PER_HORIZON, HORIZONS, REGIME_SPECS')
s=s.replace('MAX_ABS_D_LIMIT = 4.5\nMAX_PROTRUSION_LIMIT = 3.5\n','').replace('540.0','840.0')
s=s.replace('    def close(self):','''    def stream_course(self, case):
        # Only the parent has the full course. A committed scan is immutable.
        history = np.empty((0, *case["plan"].shape))
        for i in range(len(case["fx"])):
            packet = {k: v[i:i+1] if k in ("hu", "sigma", "bone", "fx") else v
                      for k, v in case.items()}
            packet["history"] = history
            row = self.call(packet)
            history = np.concatenate((history, row))
        return history

    def close(self):''')
s=s.replace('        raw = _read_exact(self.proc.stdout.fileno(), out_len, deadline)','''        if out_len != case["hu"][...,0].size * 8:
            raise ValueError("Invalid output size")
        raw = _read_exact(self.proc.stdout.fileno(), out_len, deadline)''').replace('        return arr\n','''        if not ((arr >= 20) & (arr <= 120)).all():
            raise ValueError("Invalid returned radii")
        return arr
''')
s=s.replace('runner.call(bcase, timeout_sec=CASE_TIMEOUT_SEC)','runner.stream_course(bcase)').replace('runner.call(bcase0, timeout_sec=CASE_TIMEOUT_SEC)','runner.stream_course(bcase0)').replace('runner.call(case, timeout_sec=CASE_TIMEOUT_SEC)','runner.stream_course(case)')
s=s.replace('ok_b = (bm["max_abs_d"] <= MAX_ABS_D_LIMIT) and (bm["protrusion"] <= MAX_PROTRUSION_LIMIT)','ok_b = all(np.isfinite(list(bm.values())))')
s=s.replace('12-regime x 12-course','6-regime x 24-course').replace('12 regime','6 regime').replace('== 12, f"Expected 12 courses','== COURSES_PER_HORIZON*len(HORIZONS), f"Incomplete courses')
s=s[:s.index('            # Pointwise safeguards')] +s[s.index('        runtime_sec = round'):]
s=s.replace('pooled_and_safeguards','pooled').replace('        suite_aborted = False\n','').replace('                    suite_aborted = True\n','')
s=s.replace('        if worker_error is None:\n            results["pooled_summary"]','''        if time.monotonic()-t_start > SUITE_TIMEOUT_SEC:
            raise TimeoutError("Suite timeout")
        if worker_error is None:
            results["pooled_summary"]''')
p.write_text(s)
p=Path('tests/ref_metrics.py')
s=p.read_text().replace('    skin = float(np.mean(np.abs(D)))','''    def tail(x):
        k = (x.size + 19)//20
        return np.partition(x.ravel(), -k)[-k:].mean()
    skin = float(.5*np.abs(D).mean() + .5*tail(np.abs(D)))''')
s=s.replace('    target_err = float(np.mean(np.abs(ptv_R - ptv_Y)))','''    miss = np.maximum(0., np.minimum(ptv_R,0.) - np.minimum(ptv_Y,0.))
    target_err = float(.5*np.abs(ptv_R - ptv_Y).mean() + .5*tail(miss))''').replace('    trend_err = float(np.mean(np.abs(trend_R - trend_Y)))','''    trends = []
    for n in range(3, len(R)+1):
        x = np.r_[0.,case["fx"][:n]]
        w = x - x.mean()
        trends.append(x[-1]*(w[1:] @ (delta_R[:n]-delta_Y[:n]))/(w @ w))
    trend_err = float(np.mean(np.abs(trends)))''')
p.write_text(s)
p=Path('environment/smoke.py')
s=p.read_text().replace('fx=np.array([1, 3, 5])','fx=np.array([1]), history=np.empty((0,z,a))').replace('np.ones(3)','np.ones(1)').replace('bone=np.zeros((3,','anchors=np.column_stack((20*np.cos(np.arange(24)),20*np.sin(np.arange(24)),\n                                  np.repeat([0.,21.,45.],8))),\n         bone=np.zeros((1,').replace('(3, z, a,','(1, z, a,')
p.write_text(s)
