origin=int(Path('runs/blind-seed').read_text())
assert Path('runs/blind.py').read_text()==(task/'tests/verify.py').read_text().replace('main(671315 if',f'main({origin} if')
x,y=map(parse,['blind1','blind2'])
assert x.mean==y.mean and x.rows==y.rows and len(x.rows)==12
assert all(v.reward==1 and v.peak<=3 and v.secs<120 for v in (x,y))
assert not any(local(x))
out('## Additional locked holdout\n')
out(f'After all caps and the checkpoint were frozen, a further random origin was fixed in runs/blind-seed. The two independent blocks use {origin} and {origin-351754}. The blind verifier is identical apart from the default seed. Both runs returned 1.0 and matched in every printed metric. Wall times were {x.secs:.3f} s and {y.secs:.3f} s and peak memory was {max(x.peak,y.peak):.3f} GiB.\n')
out('| Loss | Pooled | Pooled margin | Worst regime | Error / cap | Worst margin |\n|---|---:|---:|---:|---:|---:|')
for j,n in enumerate(names):
    r,i=ratio(x,j)
    out(f'| {n} | {x.mean[j]:.8f} | {100*(1-x.mean[j]/caps[j]):.2f}% | {i} | {x.rows[i][j]:.7f} / {limits[i][j]} | {100*(1-r):.2f}% |')
out('')
