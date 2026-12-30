from pathlib import Path
p=Path('a-controls/matched/consensus.py')
s=p.read_text().replace('def link(single, pair, odds):','def link(single, pair, odds, condition=False):')
i=s.index('        compat =')
j=s.index('        edge =',i)
s=s[:i]+'''        same = left[:,:,:2*k] @ right[:,:,:2*k].swapaxes(1,2)
        mixed = left[:,:,2*k:] @ right[:,:,2*k:].swapaxes(1,2)
        perms = np.array(list(permutations(range(5))))
        index = (slice(None),np.arange(5),perms)

        def match(multiplier):
            compat = np.maximum(same + multiplier*mixed, 1e-250)
            scores = np.log(compat)[index].sum(2)
            return compat, softmax(scores,axis=1)

        compat, weight = match(1.)
        if condition:
            # Condition approximately on the known number of physical
            # doublets. The log-odds derivative of its posterior mean is
            # its variance, including covariance from competing matchings.
            conditional = (mixed/compat)[index]
            mean = conditional.sum(2)
            variance = (conditional*(1.-conditional)).sum(2)
            expected = (weight*mean).sum(1,keepdims=True)
            slope = (weight*(variance+(mean-expected)**2)).sum()
            gap = round(m/2*prior)-expected.sum()
            # Temper for genotype uncertainty and screened hypotheses.
            multiplier = np.exp(.2*np.clip(gap/max(slope,1.),-1.,1.))
            compat, weight = match(multiplier)
            left[:,:,2*k:] *= np.sqrt(multiplier)
            right[:,:,2*k:] *= np.sqrt(multiplier)
        # Marginalize the one-to-one correspondence.
'''+s[j:]
s=s.replace('link(*classify(), np.sqrt(odds*.28/.72))','link(*classify(), np.sqrt(odds*.28/.72), condition=True)')
p.write_text(s)
