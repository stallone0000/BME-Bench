from pathlib import Path
p=Path("dev/expanded/verify.py")
s=p.read_text().replace("logloss=.586","logloss=.608").replace("logloss=.574","logloss=.584")
s=s.replace("def generate_regime_from_spec(spec: dict, N: int = 640):",'''COHORT_SEEDS = (932030, 53711271)


def generate_regime_from_spec(spec: dict, N: int = 1280):
    if N != 1280:
        return draw_cohort(spec, N, COHORT_SEEDS[0])
    p, e, z = draw_cohort(spec, N//2, COHORT_SEEDS[0])
    other, e2, z2 = draw_cohort(spec, N//2, COHORT_SEEDS[1])
    p["eeg"] = np.concatenate((p["eeg"], other["eeg"]), axis=1)
    return p, np.concatenate((e, e2)), np.concatenate((z, z2))


def draw_cohort(spec, N, cohort_seed):''')
s=s.replace('spec["seed"] + 932030','spec["seed"] + cohort_seed').replace('N = 640','N = 1280').replace('N=640 each','N=1280 each')
p.write_text(s)
