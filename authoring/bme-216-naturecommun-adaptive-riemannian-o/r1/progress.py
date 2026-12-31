from summary import *
for n in ['dev_update','blind_run','validation_repeat',*controls]:
    run='final/'+n
    if not (here/run/'reward.txt').exists():
        if (here/run/'stdout').exists():
            print(n,len((here/run/'stdout').read_text().splitlines()),'blocks')
        continue
    curr=read(run)['metrics']
    prev=read('final/pre_tighten/'+n)['metrics']
    print(n,reward(run),curr['elapsed_sec'],all(curr[k]==prev[k] for k in ['regimes','pooled','blocks']),failures(run) if n in controls else stats(scores(run)))
