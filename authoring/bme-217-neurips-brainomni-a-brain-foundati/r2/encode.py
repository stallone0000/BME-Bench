from pathlib import Path
s=(Path(__file__).parent/'previous/solution/codec.inc').read_text()
s=s.replace('        # Each optional', '''        def prefix(level):
            return (np.floor(level/1.6)+.5)*1.6

        # Each optional''')
s=s.replace('                order = np.argsort(gram.diagonal())','''                # A full-resolution sample and its two-byte fallback share
                # their upper bit planes. Keep separate residuals in the
                # triangularized receiver coordinates for both paths.
                base_gram = 10*(bipolar.T@bipolar)+.15*np.eye(S)
                order = np.argsort(gram.diagonal()+base_gram.diagonal())
                base_R = np.linalg.cholesky(base_gram[order][:,order]).T''')
s=s.replace('                costs = np.zeros((len(t), 1))','                coarse = np.zeros_like(paths)\n                costs = np.zeros((len(t), 1))')
s=s.replace('                    delta = np.concatenate((lo, lo+h), axis=1) - center[i, :, None]\n                    score = np.tile(costs, 2) + (np.tile(bias, 2)+upper[j, j]*delta)**2','''                    values = np.concatenate((lo, lo+h),axis=1)
                    delta = values - center[i, :, None]
                    dc = prefix(values)-z[i,t,None]
                    cb = np.einsum('btj,j->bt', coarse, base_R[j])
                    score = np.tile(costs, 2) + (np.tile(bias, 2)+upper[j, j]*delta)**2
                    score += (np.tile(cb, 2)+base_R[j,j]*dc)**2''')
s=s.replace('                    costs = score[batch, keep]','''                    coarse = coarse[batch, keep % coarse.shape[1]]
                    coarse[:, :, j] = dc[batch, keep]
                    costs = score[batch, keep]''')
s=s.replace('                best = score.argmin(axis=1)','''                source = z[order][:,t].T[:,None,:]
                base_error = prefix(errors+source)-source
                score += 9*np.abs(base_error@bipolar[:,order].T).sum(axis=-1)
                best = score.argmin(axis=1)''')
Path('solution/codec.inc').write_text(s)
