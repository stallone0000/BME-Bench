from pathlib import Path
src=Path(__file__).parent
s=(src/'front').read_text()+(src/'r0/codec').read_text()
s=s.replace('V[95:363] = .5','V[:95] = .11\n            V[95:363] = .52').replace('range(305)','range(205)').replace('penalty = .18','penalty = .115')
s=s.replace('spec = torch.fft.rfft(diff,norm=\'ortho\')[:,48:182]','''spectrum = torch.fft.rfft(diff,norm='ortho')
            spec = spectrum[:,48:182]
            low = 2*spectrum[:,:48].abs().square().sum(1) - spectrum[:,0].abs().square()
            # Penalize concentration in the highest-energy short windows.
            localized = diff.unfold(1,32,8).square().mean(2)*N
            burst = localized.pow(4).mean(1).clamp_min(1.e-20).pow(.25)''').replace('sum(1)+band','sum(1)+band+8*low+.3*burst')
# Protect very small floors
s=s.replace('.norm(dim=1)\n        penalty', '.norm(dim=1).clamp_min(.01)\n        penalty')
Path('solution/codec').write_text(s)
p=Path('tests/grade.py')
s=(src/'r0/tests/grade.py').read_text()
s=s.replace('x_shuffled=suite_192["x_shuffled"]','x_shuffled=suite_192["observed"]')
s=s.replace('    with torch.no_grad():\n        fx', '''    l_sq = (np.abs(fft_e[:, 0])**2 + 2*np.sum(np.abs(fft_e[:, 1:48])**2, axis=1))/d_denom
    windows = np.lib.stride_tricks.sliding_window_view(err, 32, axis=1)
    t_sq = 464*np.max(np.mean(windows**2, axis=-1), axis=1)/d_denom

    with torch.no_grad():
        fx''')
s=s.replace('return {"W_sq":','return {"L_sq": l_sq, "T_sq": t_sq, "W_sq":').replace('in [("W", "W_sq")','in [("L", "L_sq"), ("T", "T_sq"), ("W", "W_sq")')
s=s.replace('("W", "H", "R0", "R48")','("W", "H", "L", "T", "R0", "R48")')
s=s.replace('{"W": 0.77','{"L": 0.25, "T": 2.6, "W": 0.77').replace('{"W": 1.00','{"L": 0.25, "T": 2.6, "W": 1.00')
s=s.replace('>= 2 * min_rows','>= 2 * min_rows\n            and cnt["model_fwd_views"] <= 448 * min_rows').replace('>= 384','>= 384\n        and q192_cnt["model_fwd_views"] <= 448 * 192')
s=s.replace('All 12','All 6')
p.write_text(s)
