from header import *
s=Path('prerepair.sh').read_text()
s=s.replace('            legal = eligible.clone()', '''            if h is not None and trial >= 8:
                jitter = torch.rand(n,dtype=torch.double,generator=rng)
            legal = eligible.clone()''')
s=s.replace('                    gain += (jitter-1)*gain.abs().mean()', '''                    if trial < 8:
                        gain += (jitter-1)*gain.abs().mean()
                    else:
                        # Reopen degrees of freedom by exchanging pinned keys
                        # and directing admissions toward unrepresented masks.
                        noise = torch.rand(gain.shape,dtype=gain.dtype,generator=rng)
                        gain = gain/gain.abs().mean().clamp_min(1.e-9)
                        gain += 10*noise + 12*frozen[ids,None] + 4*jitter''')
s=s.replace('for trial in range(12):','for trial in range(24):')
put('solution/solve.sh',s)
