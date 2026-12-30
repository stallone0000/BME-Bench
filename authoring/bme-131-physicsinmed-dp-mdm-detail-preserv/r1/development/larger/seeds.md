## Calibration history

The generator uses the block seed plus 101 times the zero-based protocol
index plus the replica index. Changing only the block seed regenerates the
anatomy, coils, shot trajectories, stochastic masks, interference and
noise. The periodic protocol retains its deterministic line pattern.
The reference and acquisition generator were fixed before the first
formal validation runs. Earlier development used 131881 and 527321.
A first check with 804173 exposed excess reserve in several maxima.
Another with 432719 exposed variation in trajectory error. The final
five-axis score folds absolute complex error into Calibration once,
with a half weight on squared trajectory error. The previous six-axis
draft scored absolute complex error separately as well.

The next seeds were determined from the first eight hexadecimal digits
of each successive public contract SHA-256 digest. Each was unseen when
its contract was written. Seed 1746584621 passed all checks but had
four individual maxima outside the preferred reserve band. It became
calibration data. The next two blocks passed and informed a last
calibration of staggered and burst trajectory limits and the late decay
limit. Their reruns are included for regression coverage. On the older
calibration block 1746584621 the revised late decay limit would give
27.82% reserve. The other 24 statistics are in band. This block is
retained under `r1/freeze3-runs`.

| Run | Seed | Role |
|---|---:|---|
| dev | 131881 | Shipped verifier |
| validation | 2242913000 | Fresh block after freezing the published contract |
| second | 33037157 | Earlier stress block, repeated at published limits |
| blind | 3347227629 | Earlier stress block, repeated at published limits |

The historical run label "blind" means blind at first exposure. Only
"validation" was first seen after the last freeze. No change to a seed
or threshold is made by the shipped verifier. The table below uses the
published score for each Docker replay. Raw cases, digests, test and
workspace hashes, rewards, times and memory readings are in `r1/final`.
