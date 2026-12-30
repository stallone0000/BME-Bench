from pathlib import Path
import sys
p=Path(sys.argv[1])/'tests/phantom_suite.py'
root=Path(__file__).parent
s=(Path('easy-pool')/(sys.argv[2]+'__round-1')/'tests/phantom_suite.py').read_text()
def section(a,b,text):
    global s
    s=s[:s.index(a)]+text+s[s.index(b):]
s=s.replace('Independent Role B','Material exchange and interleaved').replace('D_DIM = 15','D_DIM = 12').replace('H_DIM = 36','H_DIM = 32').replace('W_DIM = 38','W_DIM = 32').replace('N_DIM = 144','N_DIM = 120').replace('M_DIM = 24','M_DIM = 18')
section('def check_jacobian','def build_records',(root/'gen_part').read_text())
section('def compute_Q','def compute_sequence_metrics','''def compute_Q(valid, mix, alternate, profile):
    # Energy of even/odd projections on distinct row indices, before receive effects.
    norm2 = (profile**2).sum(-1)
    energy = np.einsum('ztk,kz->tz', (mix**2+alternate**2)*.5, norm2)
    return float(np.sqrt((valid*energy[:,:,None,None]).mean()))


''')
s=s.replace('def _generate_one_sequence','SEED = 7815493\n\n\ndef _generate_one_sequence').replace('20260701 +','SEED +')
s=s.replace('5.0 * rng.uniform(0.95, 1.05)','5.3 * rng.uniform(0.985, 1.015)').replace('2.5 * rng.uniform(0.95, 1.05)','2.45 * rng.uniform(0.985, 1.015)')
s=s.replace('6 short-axis rings x 12 sectors x 2 transmural layers = 144','5 short-axis rings x 12 sectors x 2 transmural layers = 120').replace('6, 12, 2','5, 12, 2').replace('24 control nodes: 3 rings x 8','18 control nodes: 3 rings x 6').replace('range(8)','range(6)').replace(' / 8.0',' / 6.0').replace('13.2, 14.8','12.6, 14.1').replace('0.08, 1.35','0.08, 1.')
section('    # Biomechanical','    # Exact clean',(root/'gen_motion').read_text())
s=s.replace('compute_m(case, C_t)','compute_m(case, C_t, Sig_t, drive)')
section('    MB_true','    # Corruptions',(root/'gen_acq').read_text())
s=s.replace('0.14, 1: 0.16, 2: 0.34, 3: 0.22','0.12, 1: 0.14, 2: 0.29, 3: 0.16')
s=s.replace('compute_Q(valid, mix, profile)','compute_Q(valid, mix, alternate, profile)').replace('"b": b_true,','"b": b_true, "leak": leak, "drive":drive,')
s=s.replace('tagged_throughplane','exchange').replace('temporal_blur_rapid','interleaving').replace('ghost_impulse_gain','slice_leakage').replace('missing_dyssynchrony','dropout_delay')
p.write_text(s)
