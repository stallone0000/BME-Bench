from pathlib import Path
import sys
file=Path(sys.argv[1])
s=file.read_text().replace('    beta[:, :3] = pred.mean(0)[:, None]', '''    mu = pred.mean(0)
    x = x-mu
    pred = pred-mu''').replace("delta = x-pred if j == 0 else x-fit","delta = x-pred if j < 3 else x-(.25*pred+.75*fit)").replace('        beta += np.clip(step[:, :, 0], -2., 2.)','''        beta += step[:, :, 0]
        mean = beta[:, :3].mean(1,keepdims=True)
        beta[:, :3] = mean + np.clip(beta[:, :3]-mean, -2.5, 2.5)''').replace('    return fit + .18*clean','    return mu + fit + .18*clean')
file.write_text(s)
