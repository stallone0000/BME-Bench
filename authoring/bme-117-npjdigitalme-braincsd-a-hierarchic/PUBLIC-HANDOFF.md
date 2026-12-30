# Round 3 public handoff

These nine SHA-256 entries cover the solver-facing task relative to its root. The offline CPU image copies only the Python modules and contract in the environment directory. The single miniature call checks schema and finiteness. The contract contains the complete acceptance table, including 60 regime and six pooled ceilings.

The full tree contains 17 UTF-8 text files. The audit checked file names and contents for source identifiers, publication details, personal and local paths, mirror strings and links. No matches, archives or symlinks were found. The independent verifier should use this handoff for the new round. Earlier audit files describe the archived round.

```text
9e2c765168e47c864e0e62bb9bb9012b45774ec2bce7bf2c7f702145f7dc3420  environment/CONTRACT.md
6afbfae1fbff558dabc7c05c2ece4d6392d60d169c8288fc6cb3f0df48f558b2  environment/Connect_gen.py
701451785b97705ec4876e52b46dda3a74ff118db2769fa06b439905d75cf378  environment/Connect_gen_f.py
3a4041c218d836eea7e330e25539285d3320beac0d2aacb691e296418cc2f6f8  environment/Dockerfile
b6edb5b7b6c546b1623035412c13032d42dd2e3e8a4cc753f0121914fdd1e4d5  environment/acquisition.py
f6c50a65a60847ea824bc84673d2fe05075b95b4bf8a529602432a2378059cd6  environment/experts.py
f6ace37914d84731e4842046d98d7a7045096fa3292edcf297d282b0d7c4e8d8  environment/smoke.py
8a4075b9683d7f9b272d2524c19815a54c979ea421821119725656d2ed890f17  instruction.md
ca121189a0d2079b6d87790ea0bd7e3ebb9a933e38f5d8305173059e68aab82b  task.toml
```

## Blind verifier sampling specification

This section is for independent reproduction. Keep the actual scans, seed values and targets private. Generate exactly three independent scans per row, using a fresh private random stream for each. Apply the equations, indexing and score reductions of the public contract. Each row is one joint distribution. Never combine parameter columns from different rows. Use all draws without screening by noise realization, error or any candidate's output. U(a,b) means continuous uniform on [a,b), N denotes a standard normal and a sign is ±1 with equal probability. All draws are independent across entries and scans unless sharing is stated.

| Row | Noise | Gap | Spike probability | Span | Motion SD | Max carry | Second fraction scale | Retention center | AR | Storage | Persist | Diversion | Swing | Loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R01 | 0.048 | 4 | 0.01 | 1.15 | 0.23 | 0.36 | 0.12 | 0.68 | 0.76 | 0.43 | 0.74 | 0.25 | 0.22 | 0.5 |
| R02 | 0.05 | 6 | 0.014 | 1.35 | 0.24 | 0.42 | 0.13 | 0.72 | 0.78 | 0.57 | 0.81 | 0.28 | 0.25 | 0.6 |
| R03 | 0.063 | 4 | 0.018 | 1.55 | 0.27 | 0.39 | 0.14 | 0.77 | 0.82 | 0.64 | 0.85 | 0.26 | 0.24 | 0.65 |
| R04 | 0.048 | 5 | 0.029 | 1.25 | 0.25 | 0.32 | 0.13 | 0.65 | 0.73 | 0.5 | 0.68 | 0.29 | 0.26 | 0.55 |
| R05 | 0.049 | 4 | 0.013 | 1.65 | 0.3 | 0.38 | 0.15 | 0.87 | 0.92 | 0.38 | 0.79 | 0.25 | 0.23 | 0.8 |
| R06 | 0.056 | 5 | 0.02 | 1.45 | 0.28 | 0.5 | 0.16 | 0.81 | 0.86 | 0.6 | 0.89 | 0.3 | 0.27 | 0.7 |
| R07 | 0.059 | 6 | 0.026 | 1.6 | 0.26 | 0.47 | 0.14 | 0.69 | 0.88 | 0.48 | 0.87 | 0.27 | 0.24 | 0.85 |
| R08 | 0.053 | 5 | 0.032 | 1.2 | 0.31 | 0.44 | 0.16 | 0.8 | 0.77 | 0.65 | 0.7 | 0.26 | 0.22 | 0.75 |
| R09 | 0.061 | 5 | 0.012 | 1.5 | 0.24 | 0.49 | 0.12 | 0.84 | 0.9 | 0.41 | 0.82 | 0.31 | 0.28 | 0.55 |
| R10 | 0.055 | 6 | 0.022 | 1.4 | 0.29 | 0.37 | 0.15 | 0.75 | 0.83 | 0.55 | 0.76 | 0.29 | 0.25 | 0.65 |

* Independently shuffle the specified network counts and a balanced allocation of 32 rows to each packet. For each event l use center (l+0.48)×200/60 + U(−0.38,0.38) and width w drawn from U(1.04,1.39). With x equal to frame minus center, the basis entry is 1.28 [exp(−0.5(x/w)²) − 0.20 exp(−0.5((x−4)/2.1)²)]. Sample only the 200 frames, with no renormalization.
* H is the one-hot network matrix. Each library entry is (0.875−u) FFᵀ + 0.11 HHᵀ + 0.015 I + u ssᵀ, where u is zero for the first seven entries and 0.59 for the last seven. Draw an independent vector s of 160 fair signs and an independent 160×12 N array F per entry. Normalize F by row to unit length. Gate entries are U(0.12,0.88). Carry entries are U(0.25,1) times max carry, except at event zero. Use the contract's independent ordered pairs and 25 realizations with shared schedule. For mate, split a uniform parcel permutation in two, then pair corresponding entries. For each block and pair draw link at one member as sign × U(0.54,0.78), negate it at the other. Use a fresh fair orientation per block shared across all realizations, independent of links and library. The simultaneous spatial rotation precedes event carry.
* Shuffle a balanced assignment of 32 parcels to each of five vascular territories. Drain maps each member of a fresh random cyclic ordering to its successor. Response is sign × U(0.22,0.48) and saturation is Loss × U(0.65,1.35) independently per parcel. Use row constants Storage, Persist, Diversion and Swing directly. Use the complete vascular balance and nonlinear spin attenuation in the contract.
* Shift is U(0,0.96) per parcel. Use the row's span, motion SD and AR in the contract. Packet decay is retention center + U(−0.08,0.05). Sensitivity is sign × U(0.28,0.65) per row parcel.
* Source zero is the observed row v. Source one is v plus a uniform choice of −2, −1, 1, 2 modulo 160, fixed across frames per v. Source two is uniform on integers 0 through 159 per sample, allowing repeats. Fraction one is second fraction scale × U(0.85,1.15), fraction two U(0.016,0.06), fraction zero the remainder. Slope equals fraction one times U(0.48,0.88) times a sign fixed per v. Fractions and slope magnitudes vary by sample.
* Nuisance columns are 0.075 times the following nine columns in order — unity, t/100−1, sin(ωt) at ω = 0.056, 0.14, 0.41, 1.2, 2.2 radians per frame, and two N columns. Sigma is noise scale × U(0.7,1.3) per sample. Use the row spike probability independently per sample before masking.
* Index draws by i = 3 × zero-based row index + zero-based replicate. Censor the union of independent 12% sample drops, frames 39 and 121, frame 199 for even i or 0 for odd i, and four intervals per network g. For each center in (15,64,113,162) start at center + 3g plus a uniform integer from −6 through 6 inclusive per network and center. Drop exactly gap frames starting there for every row in that network. Evaluate one scan per row per sweep, in order of increasing replicate then row. With only sweep one complete, zero-fill the remaining two scan error vectors in each row to obtain the lower bounds. Terminate for a bound above any ceiling. Otherwise complete three sweeps and replay i=0.
* The raw instrument uses relative echo times (0.5,1,1.5) plus U(−0.04,0.04) per frame and echo, network gains U(0.8,1.2), polarity sign per frame and navigator 0.12 N per sample. Each log echo equals (Y × gain + navigator × polarity) times relative echo time plus a common N intercept per sample. Calibrate before masking. Use the locked wrapper on the masked result.
