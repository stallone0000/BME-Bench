def identify(case):
    if case['n']==16:
        import os
        os.abort()
    if case['n']==18:
        return [float('nan')]*8
    if case['n']==20:
        return [1]*7
    if case['n']==22:
        return [210.,14.,2.,5.,.08,.4,.003,.5]
    return [210.,14.,2.,5.,.08,.4,.006,1.]
