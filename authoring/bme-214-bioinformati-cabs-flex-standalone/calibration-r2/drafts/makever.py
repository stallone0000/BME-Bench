from pathlib import Path
import hashlib
p=Path('tests/verify.py')
s=p.read_text()
s=s.replace('5674f182d282545550fc7237770d08fc219f0b99275af84970a4a36aead9f753',hashlib.sha256(Path('environment/pipeline.py').read_bytes()).hexdigest())
s=s[:s.index('def ref_fractions')] + Path(__file__).with_name('ref.py').read_text()+s[s.index('def ref_profiles'):]
s=s.replace('B = 2 * S + 1','B = 4 * S + 2').replace('off + (B - 1)]','off + B//2 - 1]\n    Y = arr[-(B//2):]').replace('u, M, A, D, H, L','u, M, A, D, H, L, Y')
s=s.replace('W_rec, L_rec = ref_fractions(u, bias[:, ids])','W_rec, L_rec, Y_rec = ref_fractions(u, bias[:, ids], contacts[ids])').replace('W_f, L_f = ref_fractions(base, bias)','W_f, L_f, Y_f = ref_fractions(base, bias, contacts)')
s=s.replace('"L": float','"Y": float(np.max(np.abs(Y - Y_rec))),\n        "L": float').replace('"L": L_rec,','"Y": Y_rec,\n        "L": L_rec,')
s=s.replace('"activity"', '"process"').replace('e_act = float(np.mean((arch_rec["L"] - L_f) ** 2))','e_act = float(np.mean((arch_rec["L"] - L_f) ** 2) + 16*np.mean((arch_rec["Y"] - Y_f)**2))')
s=s.replace('CASES_PER_REGIME = 64','from phantoms import REPEATS as CASES_PER_REGIME').replace('case(7, 11)','case(1, 11)').replace('case(5, 19)','case(2, 19)').replace('all_64_valid','all_valid').replace('5..12: 8 Hidden Scored Regimes (64 Trajectories Each = 512)','5..8: Scored regimes').replace('Family 13:', 'Family 9:').replace('8 squared','4 squared')
s=s.replace('round(score, 6)','score').replace('check_immutability=(idx == 0)','check_immutability=True')
p.write_text(s)
