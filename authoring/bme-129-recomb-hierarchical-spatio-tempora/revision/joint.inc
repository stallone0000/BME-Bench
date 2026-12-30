        # Revisit neighboring windows together. Rank proposals locally but
        # accept only improvements to the exact whole-run observation loss.
        def residual():
            return ((pack(self(field))-target).square()*mask).sum(1)

        costs = residual()
        best = costs.sum()
        for j in (costs[:-1]+costs[1:]).argsort(descending=True)[:5]:
            ix = idx[j:j+2]
            innovation = target[ix]-pack(self(field))[ix]+field[ix].flatten(1)@transfer
            loss = ((design[ix]-innovation[:,None]).square()*mask[ix,None]).sum(-1)
            shortlist = loss.view(2,-1,len(flips)).min(1)
            patterns = shortlist.values.topk(3,largest=False).indices
            trials = patterns+len(flips)*shortlist.indices.gather(1,patterns)
            trials = torch.cat((choice[ix,None],trials),1)
            for trial in torch.cartesian_prod(*[row.unique() for row in trials]):
                if torch.equal(trial,choice[ix]):
                    continue
                field[ix] = bank[ix,trial]
                cost = residual().sum()
                if cost < best:
                    choice[ix] = trial
                    best = cost
            field[ix] = bank[ix,choice[ix]]
