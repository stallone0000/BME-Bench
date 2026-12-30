def design(fit):
    # Four complete independent hierarchical support fits. Reoptimize each
    # fixed top-2 face with augmented multipliers and exact Newton projection.
    candidates = []
    for i in range(4):
        fit.mult.fill(0.)
        fit.penalty = .22
        fit.power = 1
        a,m = search(fit,i)
        fit.power = 9
        a,m = finish(fit,a,m)
        h = expnorm(m[:K]) @ features(a@fit.x)
        errors = fit.eval(a@fit.x,m,True)*np.sqrt(fit.w)
        candidates.append(((abs(h-fit.center).max()>2.e-8,
                            np.max(errors) + np.linalg.norm(errors)/3),a,m))
    return min(candidates,key=lambda r:r[0])[1:]


def calibrate(x, questions, gates, slots):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1, user_api='blas'):
        fit = Fit(x.numpy().reshape(4,-1,8),questions.numpy(),gates.numpy())
        a,m = design(fit)
    return torch.from_numpy(np.tile(np.log(a+1.e-22),(1,4))),torch.from_numpy(m)
