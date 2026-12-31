from pathlib import Path
import re
p=Path("tests/hidden_phantom.py")
s=p.read_text()
s=s[:s.index('# 12 distinct')]+'REGIMES = [\n'+''.join(re.findall(r'^    \{\n.*?^    \},\n',s,re.S|re.M)[i] for i in [1,3,5,6,8,11])+s[s.index(']\n\n\nclass SiteModel'):]
s=s.replace('12 distinct','6 distinct').replace('24 sites','12 sites')
for i,n in enumerate([2,4,6,7,9,12],1): s=s.replace(f'R{n:02}_',f'R{i:02}_')
s=s.replace('        self.regime = regime','''        self.regime = regime
        # The thickness series is mounted on an oblique stage. Depth
        # correlates with nominal attenuation, and changes projected position.
        azimuth = rng.uniform(-math.pi, math.pi)
        self.depth = rng.uniform(1.7, 2.3) * np.array([math.cos(azimuth), math.sin(azimuth)])''')
s=s.replace('        xp = np.clip(xp, 5.5, 57.5)\n        yp = np.clip(yp, 5.5, 57.5)','''        depth = (pk - .089) / .031
        xp += depth * (self.depth[0] + .85 * nx)
        yp += depth * (self.depth[1] + .85 * ny)''')
s=s.replace('4.5, 58.5)', '2., 61.)')
s=s.replace('n_cal=128','n_cal=96').replace('np.clip(render_batch_components(ro_true).sum(axis=1), 0.0, 0.75)','render_batch_components(ro_true).sum(axis=1)')
s=s.replace('    pt_true = perturb_params(pt_sys, regime["test_jitter"], rng)','''    # Independent runs on the same rig. The current stage moves between runs.
    # The reference term in the reconstruction remains in archive coordinates.
    reference = perturb_params(pt_sys, (.38, .055, .065, .13), rng)
    current = pt_sys.copy()
    strength = np.empty((n_test, 1, 1))
    sensitivity = np.empty_like(strength)
    for k, mode in enumerate(rng.permutation(4)):
        take = slice(k*64, (k+1)*64)
        angle = rng.uniform(-math.pi, math.pi)
        distance = rng.uniform(4.7, 7.1)
        current[take, :, :2] += distance * np.array([math.cos(angle), math.sin(angle)])
        strength[take] = [-.78, -.46, .5, .82][mode] + rng.uniform(-.055, .055)
        sensitivity[take] = [.78, 1.23, .81, 1.19][mode ^ int(seed % 2)] + rng.uniform(-.04, .04)
    pos, width, theta, peak = regime["test_jitter"]
    pt_true = perturb_params(current, (.78*pos, width, theta, peak), rng)''')
s=s.replace('    pt_img = pt_T.sum(axis=1) + nuis','''    pt_img = (sensitivity * pt_T.sum(axis=1)
              + strength * render_batch_components(reference).sum(axis=1) + nuis)''')
s=s.replace('mode ^ int(seed % 2)','mode ^ flip').replace('    for k, mode','    flip = int(rng.integers(2))\n    for k, mode')
p.write_text(s)
p=Path('tests/run_verifier.py')
s=p.read_text().replace('N_CAL = 128','N_CAL = 96').replace('73910421','8712293').replace('24 sites across 12','12 sites across 6').replace('12 regimes x 2 independent sites = 24','6 regimes x 2 independent sites = 12').replace('after_24','after_12').replace('stderr=subprocess.PIPE','stderr=None')
s=s.replace('    pred_cov = fixed_covariance(proxy)', '''    if proxy.shape != site_data["ro_target"].shape:
        raise ValueError("incorrect forecast shape")
    pred_cov = fixed_covariance(proxy)''')
a=s.index('                    # Step B:')
b=s.index('                    site_metrics.append',a)
s=s[:a]+'''                    try:
                        props, peak = paired_stream(proc, site_data)
                        worker_peak_mib = max(worker_peak_mib, peak)
                        metrics, snap = _validate_and_score_site(site_data, proxy, props)
                    except Exception as exc:
                        record_case("contract_invariants_and_resources", f"{r_name}_s{s_idx}_paired", False, str(exc))
                        all_sites_valid = False
                        fatal_error = str(exc)
                        break

'''+s[b:]
a=s.index('            _send_msg(',s.index('            rf2 = '))
b=s.index('                    d_cov',a)
s=s[:a]+'''            if rf2 is not None and rf2[0].get("status") == "ok":
                try:
                    props, peak = paired_stream(proc, site0_data)
                    worker_peak_mib = max(worker_peak_mib, peak)
                    _, snap2 = _validate_and_score_site(site0_data, rf2[1]["proxy"], props)
'''+s[b:]
s=s.replace('def run_evaluation(','''def paired_stream(proc, data):
    # A return commits the packet. No subsequent packet is visible yet.
    pieces = []
    peak = 0
    for start in range(0, N_TEST, 64):
        ix = slice(start, start+64)
        _send_msg(proc.stdin, {"cmd": "propose"}, {
            "cal_images": data["cal_images"], "cal_reports": data["cal_reports"],
            "images": data["pt_images"][ix], "reports": data["pt_reports"][ix],
        })
        reply = _recv_msg(proc.stdout)
        if not reply or reply[0].get("status") != "ok":
            raise ValueError(reply[0].get("error", "worker crash") if reply else "worker EOF")
        meta, part = reply
        peak = max(peak, float(meta["worker_peak_mib"]))
        for key, tail in zip(("queries","keys","mass","words","visual"),
                             ((4,8),(4096,8),(4,),(4,8),(5,8))):
            if part[key].shape != (64, *tail):
                raise ValueError(f"invalid packet shape for {key}")
        pieces.append(part)
    return {key: np.concatenate([p[key] for p in pieces]) for key in pieces[0]}, peak


def run_evaluation(''')
s=s.replace('                        _ = fixed_covariance(proxy)','''                        if proxy.shape != (N_TEST, 64, 64):
                            raise ValueError("incorrect forecast shape")
                        _ = fixed_covariance(proxy)''')
p.write_text(s)
p=Path('tests/golden_readers.py')
s=p.read_text().replace('    out = tuple(t.numpy()', '''    allocation = F.softmax(torch.bmm(words, visual.transpose(1, 2)) / 0.1, dim=-1)
    if not torch.isfinite(allocation).all() or float(allocation[:, :, :4].sum(1).max()) > 1.0001:
        raise ValueError("visual slot capacity exceeded")
    out = tuple(t.numpy()''')
p.write_text(s)
