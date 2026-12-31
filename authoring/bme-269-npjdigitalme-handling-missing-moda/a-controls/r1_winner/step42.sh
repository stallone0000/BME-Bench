python3 - <<'PY'
p='survival.py'
s=open(p).read().replace('            rank = width - 1 - split if ratios[split] > 4 else width','''            if ratios[split] > 4:
                rank = width - 1 - split
            else:
                noise_floor = np.median(eigenvalue[:width // 2])
                rank = np.count_nonzero(eigenvalue > 3 * noise_floor)
            rank = min(rank, width // 2)''')
s=s.replace('        priors = [(np.zeros(rank), unit * 3) for _ in models]', '''        pattern = mask.reshape(len(data), *x.shape[1:]).any(axis=2) @ np.array([1, 2, 4])
        priors = [(np.zeros(rank), unit * 3) for _ in models]
        cohort_models = models.copy()''')
s=s.replace('        version = np.full(len(models), 1 / len(models))','        version = np.full((8, len(models)), 1 / len(models))')
s=s.replace('zip(models, priors, initial)','zip(cohort_models, priors, initial)').replace('enumerate(zip(models, priors))','enumerate(zip(cohort_models, priors))')
s=s.replace(' + np.log(version)\n',' + np.log(version[pattern])\n')
s=s.replace('            version = (probability.sum(axis=0) + 2) / (len(data) + 2 * len(models))\n            updated = []\n            for (factor, posterior, _, _), share in zip(fit, probability.T):','''            frequency = (probability.sum(axis=0) + 2) / (len(data) + 2 * len(models))
            counts = np.bincount(pattern, minlength=8)
            version = np.column_stack([
                (np.bincount(pattern, weights=share, minlength=8) + 32 * prevalence) / (counts + 32)
                for share, prevalence in zip(probability.T, frequency)
            ])
            updated = []
            for k, ((factor, posterior, _, good), share) in enumerate(zip(fit, probability.T)):
                offset, loading, cross, local_minor, noise, panel_rate, broad = models[k]
                available = mask * share[:, None]
                fault_rate = ((available * (1 - good)).sum() + 300 * panel_rate) / (available.sum() + 300)
                cohort_models[k] = (offset, loading, cross, local_minor, noise, np.clip(fault_rate, 0.007, 0.4), broad)''')
s=s.replace('zip(models, priors, fit)','zip(cohort_models, priors, fit)')
open(p,'w').write(s)
PY
