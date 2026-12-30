from pathlib import Path
s=Path('v2').read_text().replace('        if h is None:\n            ids =', '''        # Two bank-disjoint paths to the masked keys of each view.
        hit = (mask[1:].T[:,:,None] & (bank[:,None,None] == torch.arange(5))).long()
        def deficit(counts):
            return (2 - (counts>0).sum(-1)).relu().sum(-1)
        if h is None:
            ids =''').replace('                score[ids] = -torch.inf','''                if not uncovered.any():
                    remaining = deficit(hit[ids].sum(0)+hit)
                    score[remaining > remaining[score.isfinite()].min()] = -torch.inf
                score[ids] = -torch.inf''').replace('                gain[~ok] = -torch.inf\n                if gain.max() <= 0:', '''                counts = hit[ids].sum(0)
                left = deficit(counts - hit[ids,None] + hit)
                if not ok.any():
                    break
                gain[(~ok) | (left > left[ok].min())] = -torch.inf
                if gain.max() <= 0 and deficit(counts)==0:''')
Path('body').write_text(s)
