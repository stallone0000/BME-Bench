from header import *
s=Path('prerepair.sh').read_text()
s=s.replace('                    if j>=preferred+trial%2', '                    if j>=preferred+int(trial>=6)')
s=s.replace('                    gain += (jitter-1)*gain.abs().mean()', '''                    if trial==0:
                        pass
                    elif trial<6:
                        gain += torch.rand(gain.shape,dtype=gain.dtype,generator=rng)*gain.abs().mean()*trial
                    else:
                        # Try exchanging pinned keys to recover free coefficients.
                        noise = torch.rand(gain.shape,dtype=gain.dtype,generator=rng)
                        gain = gain/gain.abs().mean().clamp_min(1.e-9)
                        gain += 8*noise + 12*frozen[ids,None]''').replace('if trial==0:\n                        pass\n                    elif trial<6:', 'if 0 < trial < 6:').replace('                    else:\n                        # Try exchanging','                    elif trial >= 6:\n                        # Try exchanging')
s=s.replace('for trial in range(12):','for trial in range(16):')
put('solution/solve.sh',s)
