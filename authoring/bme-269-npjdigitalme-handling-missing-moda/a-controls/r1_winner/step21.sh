python3 - <<'PY'
p='survival.py'
s=open(p).read().replace('def _infer_patients(data, observed, model, prior, initial):','def _infer_patients(data, observed, model, prior, initial, start_mask=None):').replace('    if initial is None:\n        adjusted = residual','    if initial is None:\n        start_mask = observed if start_mask is None else start_mask\n        adjusted = residual').replace('precision = observed / (soft *','precision = start_mask / (soft *').replace('precision = observed * (good / (variance * expansion) + (1 - good) / broad)','precision = observed * (good / (variance * expansion) + (1 - good) / (4 * broad))').replace('precision = probability / noise + (1 - probability) / broad','precision = probability / noise + (1 - probability) / (4 * broad)')
s=s.replace('            evidence = np.column_stack', '''            if iteration == 0:
                rng = np.random.default_rng(743)
                for _ in range(4):
                    start_mask = mask & (rng.random(mask.shape) > 0.24)
                    for k, (model, prior) in enumerate(zip(models, priors)):
                        alternative = _infer_patients(data, mask, model, prior, None, start_mask)
                        better = alternative[2] > fit[k][2]
                        fit[k] = tuple(np.where(
                            better.reshape((-1,) + (1,) * (value.ndim - 1)), value, old
                        ) for value, old in zip(alternative, fit[k]))
            evidence = np.column_stack''')
open(p,'w').write(s)
PY
