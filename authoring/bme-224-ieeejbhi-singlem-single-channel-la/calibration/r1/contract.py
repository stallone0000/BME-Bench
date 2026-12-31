from pathlib import Path
p=Path('environment/CONTRACT.md')
s=p.read_text()
s=s[:s.index("Work within")] + """Work within 2 CPU threads. Peak candidate process RSS (Linux ru_maxrss) must be at most 3 GiB and peak PyTorch CUDA reserved memory at most 2 GiB. The candidate subprocess has 480 s for startup, all calls and output. Complete verification has 600 s.

## Acquisition and hidden state

Both methods take contiguous CUDA float32 rows [B,464]. Time increases to the right at 128 Hz, starting at sample 0. The latent target u is one uninterrupted, offline scalp EEG segment in µV, finite, |u| ≤ 100, with positive distortion denominator D below. The simulated source undergoes nominal 0.5–50 Hz conditioning (fourth-order Butterworth forward and backward, including edge transients), amplitude scaling and small broadband readout noise (0.035 µV RMS nominal). Broadband readout noise, nonstationary rhythms, slow waves, evoked responses, spikes, residual ocular, muscle and contact artifacts all belong to the target.

Only the transmitter sees acquisition faults. Its input x is u plus an unmarked piecewise constant digital offset, rounded to float32 without clipping. Zero to six disjoint runs last 1–24 samples each. Each run adds one of −48, −32, −16, 16, 32, 48 µV. At least 28 unaffected samples separate successive runs and protect each record end. Elsewhere the offset is zero. Neither u, regime, run count, locations nor amplitudes are provided. Fault prevalence and duration statistics can shift with recording conditions. A broad excursion in u may be genuine. All 464 observed samples are available together. Rows are independent. Do not mutate inputs or use information from other rows, their order or previous calls.

""" + s[s.index("## Receiver"):]
s=s.replace("Axis 1 selects","Apply this method directly to its argument, with no acquisition correction inside the receiver. Axis 1 selects")
s=s.replace("The verifier monitors calls to this method (at least B input rows in total during packing) and CUDA forward execution in both stages. The quality batch contains 192 rows in shuffled order. Support smaller batches down to one for development.","""For each pack call the verifier counts at least B CUDA float32 rows through this method, and between 2B and 448B views inclusive through the supplied model's forward hooks. Each positional CUDA float32 input of shape [v,4,128] consumes v views, including all probes, repeats and subbatches. Backpropagation itself consumes no views. The convolutional and global attention modules must execute on CUDA. All encoder evaluations must go through the hooked model. The separate receiver probe is outside this budget and requires at least 14 views.

Support B from 1 to 192. Before one shuffled quality batch of 192, the verifier checks interface, wire and execution rules on batches of sizes 1, 3, 4, 4, 4 including low-amplitude and near-bound traces. The middle two four-row calls differ by a permutation. For each of the six metrics below computed over those four records (fault-free), |a−b| / max(a,b,0.05) must be ≤ 0.15 between the two orders. Quality limits apply only to the 192-row batch.""")
s=s.replace("original samples x","pre-fault samples u").replace('dct(x,','dct(u,').replace('e = y − x','e = y − u').replace('receiver on x','receiver on u')
s=s.replace("* R0 and", """* L measures slow and rhythmic residual energy, (|F[0]|² + 2 sum(|F[k]|² for k=1,…,47))/D.
* T protects local morphology. For every start i=0,…,432, take the sum of e² from i through i+31 inclusive. T is 464/32 times the largest such sum divided by D.
* R0 and""")
s=s.replace("every one of the 12 individual regime limits (16 traces each)","every one of the six acquisition regime limits (32 traces each)")
s=s[:s.index('| Scope')] + """| Scope | W | H | L | T | R0 | R48 |
|---|---:|---:|---:|---:|---:|---:|
"""
p.write_text(s)
