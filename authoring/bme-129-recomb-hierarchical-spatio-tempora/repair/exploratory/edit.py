from pathlib import Path
p=Path("tests/cohort.py")
s=p.read_text().replace('def phantom(site, model):','design = SITES\n\ndef make(site, model):').replace('    ideal = model(scanner(target,mix,nuis+motion*power[:,None,None]))','''    measured = scanner(target,mix,nuis+motion*power[:,None,None])
    ideal = model(measured)
    # Independent polarity conventions in locally refitted component maps.
    polarity = torch.tensor(rng.choice([-1.,1.],size=(k,4))).repeat_interleave(4,1)
    archive = model(measured * polarity[:,:,None] * polarity[:,None,:])''').replace("'),ideal,", "'),archive,").replace("return rec, pearson(x,l,2), target, ideal, power","return rec, (pearson(x,l,2), target, ideal, power)")
p.write_text(s)
p=Path('tests/check.py')
s=p.read_text().replace('    T.set_default_dtype(T.float64)','    T.set_num_threads(1)')
p.write_text(s)
p=Path("solution/reconstruct.inc")
s=p.read_text().replace('        def discrepancy', '''        # Candidate relative orientations, fixing the irrelevant common sign.
        from itertools import product
        signs = K.new_tensor([[1,*v] for v in product((-1,1),repeat=3)]).repeat_interleave(4,1)
        flips = signs[:,:,None]*signs[:,None,:]
        seed_blocks = decode(trend)[0]
        base = scanner(windows(seed_blocks,mu,sd,w),record['mixing'],
                       record['nuisance']+.5*record['motion'])

        def mismatch(field):
            return sum(((y-t).square()*mask).flatten(1).sum(1)
                       for y,t,mask in zip(self(field),data,weights))

        errors = torch.stack([mismatch(base*g) for g in flips])
        orientation = flips[errors.argmin(0)]
        # Refine one frame at a time with its actual temporal context.
        for sweep in range(3):
            field = base*orientation
            changed = False
            for j in range(k):
                trials = []
                for g in flips:
                    field[j] = base[j]*g
                    trials.append(mismatch(field).sum())
                best = flips[torch.stack(trials).argmin()]
                changed |= not torch.equal(best,orientation[j])
                orientation[j] = best
                field[j] = base[j]*best
            if not changed:
                break

        def discrepancy''').replace("record['mixing'],noise))","record['mixing'],noise)*orientation)").replace('maxiter=230','maxiter=145').replace('maxiter=125','maxiter=90')
p.write_text(s)
