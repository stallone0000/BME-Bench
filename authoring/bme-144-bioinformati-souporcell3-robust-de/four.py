from pathlib import Path
p=Path('tests/hidden_suite.py')
s=p.read_text().replace('from dataclasses import dataclass','from dataclasses import dataclass, replace')
s=s.replace('    "Expression",\n    "Background",\n','')
s=s.replace('    """Return 18 independent scored experiment specs (3 per regime)."""\n    return [','    """Cross four stresses with two sets of three capture designs each."""\n    designs = [')
i=s.index('\n\ndef _make_pedigree')
s=s[:i]+'''
    # Each family has a primary series and a second independently seeded
    # series in which the same stress interacts with another mechanism.
    def series(name, start, offset, **kwargs):
        return [replace(x, regime=name, seed=x.seed+offset,
                        exp_id=name.lower()+"_"+str(i+3), **kwargs)
                for i,x in enumerate(designs[start:start+3])]

    return (designs[:3] + series("Skew",12,1000,skew_mode="severe")
            + designs[3:6] + series("Sibships",9,2000,ped_mode="sibships_dense")
            + designs[6:9] + series("Coincidence",12,3000,mean_pos_extra=.43,
                                     lane_bursts=(.64,.58,.62,.60))
            + designs[15:] + series("Compound",9,4000,skew_mode="moderate_skew",
                                     ped_mode="compound",amb_mode="shifted",
                                     lane_bursts=(.48,.56,.54,.50)))

'''+s[i:]
p.write_text(s)
p=Path('tests/verify.py')
s=p.read_text().replace('18 Independent Scored Experiments (6 Regimes x 3)','24 Independent Scored Experiments (4 Regimes x 6)').replace('len(exps) == 3','len(exps) == 6').replace('len(exps)}/3','len(exps)}/6').replace('len(all_exp_metrics) == 18','len(all_exp_metrics) == 24').replace('len(all_exp_metrics)}/18','len(all_exp_metrics)}/24')
s=s.replace('800.0','960.0').replace('800s','960s')
# Quantify both omitted true partners and the calibration of the entire assignment.
s=s.replace('doublet_nll = float(np.mean(-np.log(np.maximum(p_true_pair, 1e-12))))','doublet_nll = float(np.sqrt(np.mean(-np.log(np.maximum(p_true_pair, 1e-12)))))')
s=s.replace('pair_err = float(np.mean(pred_pair_idx != true_pair_idx))','pair_err = float(np.sqrt(np.mean(pred_pair_idx != true_pair_idx)))')
s=s.replace('next_stats = trusted_bridge.transfer(read_in, prob_r1)','next_stats, _ = trusted_bridge.retain(read_in, r1[0], prob_r1)')
s=s.replace('stdout=subprocess.PIPE,\n            stderr=subprocess.PIPE,','stdout=subprocess.DEVNULL,\n            stderr=error_log,')
s=s.replace('        proc = subprocess.Popen(', '        error_log = tempfile.TemporaryFile(dir=io_dir)\n        proc = subprocess.Popen(')
s=s.replace('        stdout_bytes = proc.stdout.read() if proc.stdout else b""\n        stderr_bytes = proc.stderr.read() if proc.stderr else b""\n        proc.stdout.close()\n        proc.stderr.close()', '''        error_log.seek(max(0, error_log.tell()-4096))
        stderr_bytes = error_log.read()
        error_log.close()''')
p.write_text(s)
p=Path('environment/CONTRACT.md')
s=p.read_text().replace('18 independent scored experiments, three in each of six regimes','24 independent scored experiments, six in each of four regimes').replace('all 18 experiments','all 24 experiments').replace('800 seconds','960 seconds').replace('Mean of −ln(max(P, 10⁻¹²))','Square root of the mean of −ln(max(P, 10⁻¹²))').replace('Fraction of true doublets for which','RMS of the binary error indicator on true doublets, equal to 1 when')
p.write_text(s)
