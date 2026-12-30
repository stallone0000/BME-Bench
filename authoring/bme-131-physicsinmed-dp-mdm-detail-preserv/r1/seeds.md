## Calibration history and seed freeze

Each 24-train suite uses two independent blocks. A generator seed equals
the block base plus 101 times the zero-based protocol index plus replica
index 0 to 2. The two blocks thus give six trains per protocol. Changing
only those bases regenerates anatomy, coil rotation and noise scales,
shot trajectories, random masks, interference and noise. Periodic lines
retain the prescribed geometry.

| Suite | Block bases | Use |
|---|---|---|
| dev | 131881, 3347227629 | Shipped verifier |
| stress | 2242913000, 33037157 | Additional calibration data with the same physical model |
| validation | 723285053, 1909723583 | Entirely unseen at the 24-train freeze |

The fresh bases are the first two 32-bit words of the SHA-256 digest of
the frozen 24-train contract, with most significant byte first. The
private runner substitutes the bases in a temporary test copy. The
shipped checker accepts no runtime override. No echo, train or protocol
is filtered from any of the three suites.

Earlier 12-train development and calibration used bases 131881, 527321,
804173, 432719 and successive contract-derived blocks 1746584621,
33037157, 3347227629 and 2242913000. The first four used a preliminary
six-column score. The five-axis version folds absolute complex error
into Calibration once and uses half weight on squared shot phase error.
The last four blocks all passed at first exposure. Maxima over three
trains proved sensitive to sampling variation. For example, the last
12-train freeze gave 23.62% reserve on development late decay and 13.07%
on the then-fresh block. The larger evaluation doubles the number of
independent phantoms, without dropping or averaging away any per-train
ceiling. These changes left the reference and the physical simulation
of each train fixed. The prior runs are recorded separately from the
final Docker evidence.

Raw results in `r1/final` include per-train errors, the two output arrays
hashed together, module and verifier hashes, rewards, times and
cgroup memory. See `r1/frozen.sha256` for the complete task manifest.
