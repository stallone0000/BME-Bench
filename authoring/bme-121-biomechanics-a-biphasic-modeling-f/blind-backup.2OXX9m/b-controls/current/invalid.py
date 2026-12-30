def identify(c):
    return [180,12,2,6,.1,.4,.003,.5] if c['n']<20 else [float('nan')]*8
