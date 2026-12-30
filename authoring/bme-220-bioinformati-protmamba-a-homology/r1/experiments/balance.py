from pathlib import Path
p=Path('solution/solve.sh')
s=p.read_text()
s=s[:s.index('    w = np.column_stack')]+'''    # Short bursts scatter observations across more restart points.
    # Price each distortion by the measured event load of this family.
    span_len = read.sum()/max(1,np.count_nonzero(ids >= 33)//2)
    burst = np.clip((span_len/16.)**.7, .43, 1.)
    pressure = (.11*n/max(1,read.sum()))**.65
    w = np.column_stack([read * 37 * burst * pressure,
                         tail * 5 * (.04*n/tail.sum())**.25,
                         114. * ((tail == 4) | (np.arange(n)%32 == 31))])
''' + s[s.index('    codes = quantize'):]
p.write_text(s)
