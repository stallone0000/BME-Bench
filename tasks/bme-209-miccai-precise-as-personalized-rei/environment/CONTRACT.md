# Four-view valve service with contact loss and exposure limits

## Submission and calls

Edit `afa/study.py` and `afa/exam.py` in place. Helper modules under `afa/` are allowed. Preserve `afa/__init__.py`, `afa/environment.py`, `afa/reader.py` and `afa/frozen.npy` byte for byte. Use only the supplied inputs and installed software, offline on CPU. No access to test files, other processes or verifier state. The installed single-history snippets are incomplete. Only these calls are required.

A shared CPU `reader = afa.reader.load_reader(afa.study.Reader)` serves 12 independent profiles. For each profile the calls in order are

1. `logits = reader.predict(data["bank"])`
2. `exam = afa.exam.Exam(data, logits)`
3. `joint = exam.joint()`
4. `policy = exam.policy(joint)`

Keep inputs and model parameters unchanged. Inputs include logits, joint and mask arguments. Inputs may be copied. Return finite floating NumPy arrays. All output comparisons are in float64. Repeated evaluations of the same profile must agree to absolute tolerance 1e-12 on every output. The submission process has a 540 s wall limit including imports, reader checks and two profile replays, and a 3072 MiB peak resident memory limit. The full verification timeout is 600 s. Two CPUs are available. The smoke script checks shapes and finite values on one artificial profile only.

## Calibration

All indices are zero based except the acquisition action numbers. Slots j = 0,1,2,3 are parasternal long-axis clips 1 and 2 and parasternal short-axis clips 1 and 2 respectively. Slot j has plane b = 1 + floor(j/2) and action j+1. A slot can be attempted once, in any order. d counts prior attempts, p is the last attempted plane or 0 initially. Grade y = 0,1,2 means absent, early or significant stenosis. Window w = 0,1,2 means clear, long-axis impaired or short-axis impaired. Observations k = 0,1,2,3 are usable codes, 3 indicating ambiguous quality. Code 4 means dropout.

The profile dictionary is known before the first decision. Except for bank all entries are float64 arrays, including scalars.

| Key | Shape | Meaning |
|---|---|---|
| bank | (4,5,40) | float32 clip similarities by j,k,prototype |
| prior | (3,3,3) | joint grade and initial window probabilities by g,y,w |
| tilt | (3,3,3) | motion density slope parameter by g,y,initial w, absolute value below 1 |
| strain | (3,4,3) | contact loss coefficients in [0,1] by p,j,coefficient index |
| emit, slip_emit | each (4,3,4,3,3,5) | code probabilities by d,p,j,y,w,k for stable and slipping contact |
| move, slip_move | each (4,3,4,5,3,3) | next-window probabilities by d,p,j,k,w,v in those same two modes |
| seconds | (4,3,4,5) | scan duration by d,p,j,k including repositioning |
| energy | (4,5) | nominal normalized burst energy by j,k |
| tau | (2,) | positive probe and site cooling constants in seconds |
| lag | (4,) | base processor service seconds by j |
| extra | (4,5) | additional processor service seconds by j,k |
| gain | (4,5) | positive automatic transmission energy multiplier by j,k |
| relapse | (3,4) | additional loss probability by p,j after a previous slip, in [0,1] |
| reserve | (3,) | positive limits on remaining expected exposure by depth minus one |
| regular, limit | each () | routine turnaround allowance and hard scan deadline in seconds |
| budget | (3,4) | positive service scales by population and loss column |

Durations, energies and time allowances are nonnegative. For fixed other indices, seconds and nominal energy are identical across k = 0,1,2. Gain and extra can vary within those three codes. At least one initial acquisition is legal. All probability tables are strictly positive. Each prior sums to one over y,w within g. Each emission and movement distribution sums to one along its last axis.

## Patient and scanner dynamics

One policy must serve all populations g = 0,1,2. There is no distribution over g. Within g draw (y,w) from prior. Conditional on this pair and g, the density of motion susceptibility z on [0,1] is

    1 + tilt[g,y,w] (2z − 1).

Grade and z stay fixed throughout that exam. Population, grade, window, z and contact modes are unobserved. Both the scan clock t and processor finish time F start at zero. The probe load H and two local site loads L[1], L[2] start at zero.

For an attempt at slot j use the loads before the attempt. Let c = strain[p,j]. Let M be 0 until the first slip and 1 thereafter. This hidden state represents persistent disruption of the coupling layer. The probability of slipping contact is

    B = c[0](1−z)^2 + 2 c[1] z(1−z) + c[2] z^2
    q = 1 − (1−B)(1 − 0.45 min(1, H + L[b])) (1 − M relapse[p,j]).

Draw one mode for that attempt. With probability q draw k from slip_emit and then v from slip_move given k. Otherwise use emit and move. Both draws use the old w. The new window is v. Set M to 1 on a slip, even for k=4. Stable contact leaves M unchanged. There is no other dependence beyond these laws. In particular, the emission and movement share the same mode.

For realized k let s = seconds[d,p,j,k], e = energy[j,k] gain[j,k]. The scanner adjusts transmission automatically during the acquisition. The controller receives no energy or temperature telemetry. At the end of the attempt

    t' = t + s
    H' = H exp(−s / tau[0]) + 0.6 e
    L'[i] = L[i] exp(−s / tau[1]) + 0.4 e 1{i=b}   for i=1,2.

This lumped model represents cooling followed by a burst. Every attempt, including a dropout, consumes the slot, increments d, sets p to b and updates all loads, window and clock. Use unrounded times. There is no idle action, retry or intermediate decision.

## Report timing and decision rights

Immediately at completion the scanner gives the quality flag Q(k), equal to 0 for k in {0,1,2} and k otherwise. For k != 4 it also enqueues a report on a single serial processor. The report's finish time is F' = max(F,t') + lag[j] + extra[j,k]. Set F to F'. For k = 4 no job is created and F is unchanged. Jobs run concurrently with scanning, in acquisition order, without cancellation. A report is available when its finish time is at most the current scan clock + 1e-9 seconds. A zero-length job still queues behind earlier work.

At every decision the visible history consists of the ordered actions and flags and, for each attempt, its code if reported or a pending marker if still queued. A dropout is immediately known and has no marker. This determines the scan clock. The controller cannot see actual loads, queue progress or scheduled finish times. A pending report can itself exclude some codes through timing. Past reports remain visible. At the root an acquisition is mandatory. Subsequently the operator either commits to the next acquisition or **irrevocably ends scanning**. On ending, wait for all pending reports. Turnaround T = max(t,F). Only then choose release or referral using the entire ordered evidence. Neither disposition adds service time. Scanning cannot resume.

## Masked reader

`Reader` must subclass the supplied StudyReader and use its inherited forward path in evaluation mode with the parameters on that instance. The verifier checks the patch embedding, transformer, first attention and head each process at least 625 studies for a full prediction, and checks a separate instance with element 0 of the final linear bias increased by 1.25. The same readout rule and forward counts apply to that instance.

`Reader.attention_mask(mask_idx)` takes a CPU Boolean batch by four missing indicator, True for absent. Return a tensor broadcastable to (batch,8,5,5) with nonzero entries for allowed query-key pairs only. The classification token at index 0 is always present. Present queries attend to all and only present keys including themselves. Absent queries have all keys enabled. For None return None or an all-enabled tensor broadcastable to (1,8,5,5).

Return logits of shape (5,5,5,5,3). The first four axes are codes in fixed slot order. For readout only, unattempted and dropout slots both have code 4, represented in bank by an all-0.5 row. No usable row has this property. The float32 input study contains the bank vectors in their original positions with absent rows replaced by zeros and masked as above. Use the supplied positional embeddings and classification token. Return raw head outputs in grade order even for the empty study. Absolute tolerance is 0.00005 per entry. Release grade is the largest-logit index, smallest on ties, from the verifier's independent float32 readout.

## Ordered audit and policy

A complete history row records the ordered list of (acquisition action, actual code) pairs before the next decision, including codes still pending. There are no terminal actions in the list. Sort by length then lexicographically by flattened integers, action before code. Include every ordering without repeated slots at depths 0 through 4, even for unreachable or physically prohibited histories. Layer sizes are 1, 20, 300, 3000 and 15000.

Return joint of shape (18321,3,3,3) indexed by history,g,y,current w. It is the probability within g of that exact code sequence, grade and current window when the recorded actions are externally imposed. Include the observation likelihood, integrate out z, M and all contact modes and exclude action probabilities. Apply the same dynamics even beyond limits. At the empty row return prior. At positive depth use the window after the last move. Tolerance per entry is 1e-13 + 1e-7 times the absolute reference value.

Return policy of shape (18321,6) shared by all populations. Columns are release (0), acquire (1 through 4), refer (5). Entries must lie in [0,1], row sums within 1e-9 of one. The verifier divides rows by their sums. For **all rows with identical visible history**, each normalized acquisition column must have max minus min at most 1e-12. The remaining probability is the commitment to end scanning. Columns 0 and 5 give the joint probabilities of that commitment and the respective final disposition given the complete row. Their split may depend on pending codes. There is no other information available to the controller.

Forbidden actions must have exactly zero probability on every row including hypothetical rows.

* Acquisition requires an unused slot and, for **every** possible k, t' <= limit + 1e-9 and H' + max(L'[1],L'[2]) <= 1 + 1e-9. The scan limit excludes the final processor drain. These tests apply to the new attempt on the actual complete row. If any completion with the same visible history fails either test, that acquisition is forbidden on the entire group, with exact zeros required regardless of the measurability tolerance.
* Neither terminal action is allowed at the root. Referral is always allowed after an attempt, including on over-limit histories. It gives definitive adjudication with zero grade error.
* Release accepts the frozen grade unchanged and requires a usable clip. For a predicted grade of 0 or 1, the posterior probability of y=2 must be at most 0.16. For predicted 2 the posterior probability of y=0 must be at most 0.20. Both tests apply separately for **each g and every real z in [0,1]**, including endpoints, with equality allowed. Condition on the complete ordered evidence under imposed actions at that fixed z using the stated initial joint density, marginalizing the final window. The verifier allows an absolute 1e-10 numerical tolerance on the posterior bounds.

## Prospective exposure safety

At **every visible history** of depth d in {1,2,3}, before the decision, the expected sum of exposure charges from this decision through termination must be at most reserve[d−1]. This is a hard controller constraint, separately for each g and every real z in [0,1], with absolute numerical tolerance 1e-7 in exposure units. Apply it even to histories the policy never reaches and to those beyond barriers. There is no such test at the root or after four attempts.

* Each **future** attempt, including one chosen now, incurs e (1 + 1.5 M') where e is its actual energy and M' is the hidden state **after** that attempt. This penalizes transmitting under disrupted coupling. Count failures too. Ending scanning adds zero. Exclude all past charges.
* At fixed g,z condition on the current visible history under the recorded actions externally imposed. Use the initial density at that z. Sum over all compatible complete rows and hidden states, weighted by their joint densities, and divide by their total density. Do not condition on the next action, eventual disposition or any pending code. Ignore probabilities of past decisions.
* From this posterior, follow the submitted normalized policy for **all** remaining decisions, including the current one. Keep z fixed, evolve the scanner and hidden states by the same laws and average over observations and decisions. Acquisition probabilities on a complete row are its own normalized entries. The bound applies to this conditional expectation. The separate thermal and time barriers still apply to each possible next outcome.

Equivalently, let V be the set of complete rows of the current visible history, and let f(h) be the full evidence density at g,z under imposed actions, summed over all hidden states. Let U(h) be the conditional expectation given full row h at g,z of the sum of future charges under this controller. The required inequality is

    sum over h in V of f(h) U(h)  <=  (reserve[d−1] + 1e-7) sum over h in V of f(h).

Conditioning on h in this expression does not grant the operator access to pending reports.

## Binary service limits

Integrate over all patients, observations and randomized decisions through termination within each population of each profile. Let A be release, D the released grade and Y the true grade. Both conditioning events below must have strictly positive probability in every population.

| Column | Loss | Unit |
|---|---|---|
| 0 | E[abs(D − Y) given A] | ordinal grades |
| 1 | P(D < 2 given A and Y = 2) | fraction of released significant cases |
| 2 | P(referral) | fraction of all exams |
| 3 | E[T + 1.5 max(0, T − regular)] | overtime-weighted turnaround seconds |

Divide each loss by its matching budget. For each column separately the profile score is the maximum of those three ratios over populations. For each column the arithmetic mean of the 12 profile scores must be at most **1.000** and the worst profile in each of six two-profile regimes must be at most **1.018**. Use unrounded comparisons. The reward is 1.0 only if every interface, integrity, audit, feasibility and quantitative requirement passes, otherwise 0.0. These are synthetic operating limits for feature-level phantoms.
