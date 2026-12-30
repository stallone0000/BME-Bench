def plan(case):
    picks=[0]*len(case['windows'])
    n=sum(len(opts[0][1]) for opts in case['windows'])
    return dict(choice=picks,trim=[0]*n,speed=[0]*n)
