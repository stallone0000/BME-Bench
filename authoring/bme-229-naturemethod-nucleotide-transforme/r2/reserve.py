from adapt_paths import *
s=Path('../a-controls/dual.sh').read_text()
s=s.replace('                legal[ids] = False','''                legal[ids] = False
                # Account for both permanent pins and the next bank stall.
                writable = torch.ones(n,dtype=torch.bool)
                writable[ids] = ~h.pinned
                writable[legal] = False''')
s=s.replace('                    if gain.max() <= 0', '''                    if p.epoch < 3 and trial >= 5:
                        # Prefer exchanges that leave an adjustable carrier
                        # for every interval after the next commitment.
                        accessible = writable[ids,None] & (bank[ids,None] != bank)
                        stranded = (accessible.double().T @ f[ids] == 0).sum(1)
                        gain -= stranded * (1.+gain[gain.isfinite()].abs().max())
                    if trial >= 5:
                        # Repair a locked interval using a fresh carrier.
                        missing = (f[ids][~frozen[ids]].sum(0)==0)
                        if missing.any():
                            gain += f[:,missing].sum(1) * (1.+gain[gain.isfinite()].abs().max())
                    if gain.max() <= 0''')
s=s.replace('                    ids[drop] = add','''                    writable[bank==bank[add]] = False
                    ids[drop] = add''')
s=s.replace('preferred = (0,1,1,4)[p.epoch]', 'preferred = (0,1,1,4)[p.epoch]')
put('solution/solve.sh',s)
