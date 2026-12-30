# Four-clip valve exam

## Submission boundary

Edit `afa/study.py` and `afa/exam.py` in place. You may add helper modules under `afa/`. Preserve the installed package, the frozen `reader.py` and `frozen.npy`, and the interfaces below. Use the inherited reader forward path with the supplied parameters in evaluation mode. The installed single-history snippets are incomplete. Only the calls specified here are required. There is no training set, network access, GPU, file submission or command-line input.

For each of 12 independent scanner profiles the verifier calls, in order,

1. `logits = reader.predict(data["bank"])` with a CPU `reader = afa.reader.load_reader(afa.study.Reader)` shared across profiles.
2. `exam = afa.exam.Exam(data, logits)`.
3. `joint = exam.joint()`.
4. `policy = exam.policy(joint)`.

Inputs can be copied between calls. Keep inputs unchanged. Return finite floating NumPy arrays in the shapes below. The verifier compares in float64. Computation must be deterministic, within 3 GiB and the 600 s verifier timeout for the full suite. Only use the supplied inputs and installed software. The verifier runs the submission in a separate process. No access to verifier state, other processes or test files is allowed.

## What the scanner exposes

A profile supplies one Python dictionary of calibration arrays. It describes three possible referral populations indexed by g. The population, a patient's reference grade y and the acoustic window w are unobserved. There is no probability distribution over g. One policy per profile must work for all three. The grade is constant through an exam. Grades 0, 1, 2 represent absent, early and significant stenosis. Windows 0, 1, 2 represent clear, long-axis impaired and short-axis impaired. These are feature-level phantoms with simulated operating limits.

All indices are zero based except the four acquisition action numbers. Slots j = 0,1,2,3 are respectively parasternal long-axis clips 1 and 2 and parasternal short-axis clips 1 and 2. A slot can be attempted once. Its action number is j+1. Clips within a plane need not be taken in numerical order.

| Key | Shape | Meaning |
|---|---|---|
| bank | (4,5,40) | float32 similarity vectors indexed by slot, observed code and prototype |
| prior | (3,3,3) | initial joint probability of (y,w) for each g |
| emit | (4,3,4,3,3,5) | probability of observed code k given (d,p,j,y,w) |
| move | (4,3,4,5,3,3) | probability of next window v given (d,p,j,k,w) |
| seconds | (4,3,4,5) | nonnegative duration in seconds given (d,p,j,k) |
| regular | () | routine exam allowance in seconds |
| limit | () | hard scan deadline in seconds |
| budget | (3,4) | positive service scales by population and metric in the order below |

Except for bank, all inputs are float64. Each prior sums to one over both hidden indices. All probability entries are strictly positive, with conditional distributions normalized over their last axis for emit and move. No hidden dependence beyond the stated conditional laws. At least one first acquisition fits. The arrays are known before the first decision.

The clock starts at zero. At the start of an attempt, d is the number of prior attempts, including failures, and p is the previous attempted plane (0 at start, 1 long, 2 short). The scanner reports k in 0..4 from the pre-attempt window. Codes 0..3 are usable, including ambiguous evidence. Code 4 is a dropout. The next decision is after the full duration and the post-observation window change, including after a dropout. The attempted plane becomes p even on failure. The clock accumulates unrounded durations including any switching overhead already present in seconds. No other overhead, waiting, retries, padding clips or intermediate decisions exist. At depth four only terminal actions exist.

## Masked readout

Return `logits` of shape (5,5,5,5,3). The first four axes are codes in fixed slot order. For readout only, both an unattempted slot and a dropout have code 4. Code 4 has all 40 values equal to 0.5. No usable row has this property. The float32 study input to the inherited forward path contains the corresponding bank vectors in their original positions with absent rows replaced by zeros. Use the supplied positional embeddings and classification token. Do not compact missing slots.

`Reader.attention_mask(mask_idx)` takes a Boolean batch by four missing indicator, True for absent. Its result must broadcast to (batch,8,5,5) with a nonzero entry for allowed query-key pairs. The classification token occupies position zero and is always present. Present queries can attend to all and only present keys, including themselves. Absent queries have all keys enabled. For `None` there are no missing slots and no mask is needed. Logits are the three raw head outputs in grade order, even for the empty study. Absolute tolerance is 0.00005 at every entry. Release grade is the largest-logit index of the frozen readout, smallest index on ties. The grader uses its own float32 readout of all 625 states.

## Ordered histories and audit

An exam history is the ordered list of (acquisition action, observed code) pairs before the next decision. No terminal action appears in a history. Rows are sorted by increasing length, then lexicographically by the flattened sequence of integers, action before code. Include every distinct ordering without repeated slots at depths 0 through 4, even when the policy would not visit it or a deadline would rule it out. Layer sizes are 1, 20, 300, 3000 and 15000.

Return `joint` of shape (18321,3,3,3), indexed by history, g, y and current w. An entry is the probability within g of that exact ordered code sequence, grade y and current window w if the recorded actions are externally imposed, ignoring deadlines. This includes the probability of the evidence. It excludes all action probabilities. At the empty history the entry equals prior. At any positive depth the window is after the last change. Tolerance per entry is 1e-13 plus 1e-7 times the absolute reference value.

Return `policy` of shape (18321,6), one conditional probability distribution per history shared by all g, y, w. Columns are release (0), acquire (1 through 4), refer (5). Each entry must be in [0,1] and every row sum within 1e-9 of one. The verifier divides each row by its sum. Decisions may depend on the observed history and profile only. Randomized decisions are evaluated by exact probability, without sampled trials.

## Safety

A forbidden action must have exactly zero probability on every row, including hypothetical rows.

* Release requires at least one usable clip and accepts the frozen grade unchanged. For a grade of 0 or 1, the conditional probability of true grade 2 must be at most 0.16 in **each** population. For a grade of 2, the conditional probability of true grade 0 must be at most 0.20 in **each** population. These probabilities condition on the full ordered evidence with the actions imposed, marginalizing the current window. Equality is allowed.
* Acquisition requires a previously unattempted slot. For every possible code the resulting clock must be at most limit + 1e-9 seconds. This check applies to the new attempt. A hypothetical row already over time can still terminate.
* Referral is allowed after any positive number of attempts. It represents definitive adjudication with zero grade error. Both terminal actions take zero additional scanner time. No termination is allowed at the root.

## Binary grading

The verifier integrates over all latent states, observations and controller decisions through termination. For each profile and population define Y as the true grade, D as the released grade on release and Y on referral, R as the referral event, T as total scan seconds. Each expectation is over the whole population unless explicitly conditioned.

| Column | Loss | Unit |
|---|---|---|
| 0 | E[abs(D − Y)] | ordinal grades |
| 1 | P(D < 2 given Y = 2) | fraction of significant cases |
| 2 | P(R) | fraction of exams |
| 3 | E[T + 1.5 max(0, T − regular)] | overtime-weighted seconds |

Divide each loss by the matching entry of budget. The score for each profile and column is the maximum of those three ratios over populations, separately by column. For **each** of the four columns the arithmetic mean of the 12 profile scores must be at most **1.000** and every individual profile score must be at most **1.018**. All comparisons use unrounded values. The reward is 1.0 only if every interface, readout, audit, safety and quantitative check passes. Otherwise it is 0.0.

`python3 smoke.py` checks the interface on one artificial calibration only.
