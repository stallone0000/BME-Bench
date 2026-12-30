from pathlib import Path
import sys
path=Path(sys.argv[1])
src=path.read_text().replace('budget=np.array([.55,.49,.51,.92,1.18,1.15])','''budget=np.array([.535,.475,.58,.935,1.18,1.19])
    # Favor the fluid fields in the mean while penalizing any single
    # large discrepancy across the full mechanics and transport model.
    priority=np.array([.5,.5,3.25,6.25,.5,.5])''')
src=src[:src.index('        return f@f')]+'''        return priority@f+np.sum(f**16), (priority+16*f**15)@g

    def solve(start):
        return minimize(objective,start,jac=True,method='BFGS',
                        options={'maxiter':100}).x

    u=solve(np.zeros(7))
    # Correct the linearization error with an actual production sweep.
    # Keep the tangent, shifting its intercept to match this new state.
    observed=residual(features(n,m*np.exp((transform@u)@basis)))
    r=[b-A@u for b,A in zip(observed,D)]
    delta=transform@solve(u)
'''+src[src.index('    return np.clip(m*'):]
path.write_text(src)
