import cProfile, pstats
from dataset_gen import generate_cohort
from scan import scan
from glioma import PDE
from losses import Losses
def fit(subj):
    d=scan(**subj['obs'])
    p=PDE(d)
    return p.forecast(Losses(d).infer(p))
subjects,order=generate_cohort(n_per_group=2,seed=307117)
fit(subjects[0])
with cProfile.Profile() as profile:
    for s in subjects: fit(s)
pstats.Stats(profile).sort_stats('tottime').print_stats(22)
