# Round 2 public handoff

These nine SHA-256 entries cover the solver-facing task relative to its root. The offline CPU image copies only the Python modules and contract in the environment directory. The single miniature call checks schema and finiteness. The contract contains the complete acceptance table, including 72 regime and six pooled ceilings.

The full tree contains 18 UTF-8 text files. The audit checked file names and contents for source identifiers, publication details, personal and local paths, mirror strings and links. No matches, archives or symlinks were found. The independent verifier should use this handoff for the new round. Earlier audit files describe the archived round.

```text
a67ed39ec76db238e8c3697d092e7e2608d19db4fc470757deca133e83ab5f5b  environment/CONTRACT.md
6afbfae1fbff558dabc7c05c2ece4d6392d60d169c8288fc6cb3f0df48f558b2  environment/Connect_gen.py
701451785b97705ec4876e52b46dda3a74ff118db2769fa06b439905d75cf378  environment/Connect_gen_f.py
3a4041c218d836eea7e330e25539285d3320beac0d2aacb691e296418cc2f6f8  environment/Dockerfile
b6edb5b7b6c546b1623035412c13032d42dd2e3e8a4cc753f0121914fdd1e4d5  environment/acquisition.py
f6c50a65a60847ea824bc84673d2fe05075b95b4bf8a529602432a2378059cd6  environment/experts.py
2b89c84606e5b616ed8b5bd2b4d3d7b5ceeb360c67529b4afe1c4eec5b30fa5e  environment/smoke.py
fbd8dc6177b058af7d12fa48930e6e9abaa538722e05d887425068a8019cef02  instruction.md
ca121189a0d2079b6d87790ea0bd7e3ebb9a933e38f5d8305173059e68aab82b  task.toml
```

## Blind verifier sampling specification

This section is for independent reproduction. Keep the actual scans, seed values and targets private. Generate exactly two independent scans per row, using a fresh private random stream for each. Apply the equations, indexing and score reductions of the public contract. Each row is one joint distribution. Never combine parameter columns from different rows. Use all draws without screening by noise realization, error or any candidate's output. U(a,b) means continuous uniform on [a,b), N denotes a standard normal and a sign is ±1 with equal probability. All draws are independent across entries and scans unless sharing is stated.

| Row | Noise scale | Gap frames | Spike probability | Span | Motion SD | Max carry | Second fraction scale | Retention center | AR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R01 | 0.055 | 5 | 0.01 | 1.1 | 0.21 | 0.24 | 0.12 | 0.68 | 0.76 |
| R02 | 0.057 | 7 | 0.013 | 1.3 | 0.24 | 0.23 | 0.13 | 0.72 | 0.76 |
| R03 | 0.076 | 5 | 0.019 | 1.4 | 0.28 | 0.29 | 0.14 | 0.76 | 0.76 |
| R04 | 0.054 | 5 | 0.035 | 1.1 | 0.23 | 0.18 | 0.12 | 0.65 | 0.76 |
| R05 | 0.056 | 5 | 0.012 | 1.8 | 0.21 | 0.24 | 0.13 | 0.72 | 0.76 |
| R06 | 0.053 | 4 | 0.012 | 1.2 | 0.31 | 0.32 | 0.12 | 0.86 | 0.76 |
| R07 | 0.057 | 4 | 0.014 | 1.5 | 0.24 | 0.28 | 0.17 | 0.71 | 0.76 |
| R08 | 0.069 | 9 | 0.018 | 1.3 | 0.28 | 0.25 | 0.14 | 0.77 | 0.76 |
| R09 | 0.055 | 4 | 0.014 | 1.3 | 0.32 | 0.21 | 0.13 | 0.9 | 0.94 |
| R10 | 0.056 | 7 | 0.021 | 1.4 | 0.23 | 0.26 | 0.12 | 0.68 | 0.76 |
| R11 | 0.053 | 5 | 0.015 | 1.1 | 0.25 | 0.42 | 0.12 | 0.8 | 0.76 |
| R12 | 0.073 | 5 | 0.032 | 1.7 | 0.32 | 0.29 | 0.16 | 0.82 | 0.76 |

* Independently shuffle the specified network counts and a balanced allocation of 32 rows to each packet. For each event l use center (l+0.48)×200/60 + U(−0.38,0.38) and width w drawn from U(1.04,1.39). With x equal to frame minus center, the basis entry is 1.28 [exp(−0.5(x/w)²) − 0.20 exp(−0.5((x−4)/2.1)²)]. Sample only the 200 frames, with no renormalization.
* H is the one-hot network matrix. Each library entry is 0.51 FFᵀ + 0.11 HHᵀ + 0.38 I with independent 160×12 N arrays F normalized by row to unit length. Gate entries are U(0.12,0.88). Carry entries are U(0.25,1) times max carry, except at event zero. Use the contract's independent ordered pairs and 25 realizations with shared schedule.
* Shift is U(0,0.96) per parcel. Use the row's span, motion SD and AR in the contract. Packet decay is retention center + U(−0.08,0.05). Sensitivity is sign × U(0.28,0.65) per row parcel.
* Source zero is the observed row v. Source one is v plus a uniform choice of −2, −1, 1, 2 modulo 160, fixed across frames per v. Source two is uniform on integers 0 through 159 per sample, allowing repeats. Fraction one is second fraction scale × U(0.85,1.15), fraction two U(0.016,0.06), fraction zero the remainder. Slope equals fraction one times U(0.48,0.88) times a sign fixed per v. Fractions and slope magnitudes vary by sample.
* Nuisance columns are 0.075 times the following nine columns in order — unity, t/100−1, sin(ωt) at ω = 0.056, 0.14, 0.41, 1.2, 2.2 radians per frame, and two N columns. Sigma is noise scale × U(0.7,1.3) per sample. Use the row spike probability independently per sample before masking.
* Censor the union of independent 9% sample drops, frames 39 and 121, frame 199 on the first scan or 0 on the second, and one interval for each network g. Start at 12+30g plus a uniform integer from −7 through 7 inclusive per network. Drop exactly gap frames starting there for every row in that network.
* The raw instrument uses relative echo times (0.5,1,1.5) plus U(−0.04,0.04) per frame and echo, network gains U(0.8,1.2), polarity sign per frame and navigator 0.12 N per sample. Each log echo equals (Y × gain + navigator × polarity) times relative echo time plus a common N intercept per sample. Calibrate before masking. Use the locked wrapper on the masked result.
