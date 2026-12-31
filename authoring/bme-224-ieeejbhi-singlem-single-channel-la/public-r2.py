from pathlib import Path
here=Path(__file__).resolve().parent
t=here.parents[1]/'tasks'/here.name
old=t.parents[1]/'easy-pool'/(here.name+'__round-1')
(t/'instruction.md').write_text("""An EEG recorder sends one sparse packet to two clients whose analysis windows start 375 ms apart. The clients can use opposite electrode conventions. Intermittent digital offsets and changes in the relative gain of interleaved sample lanes are unmarked. Preserve the pre-fault waveform and each client's frozen features for either polarity, including through genuine transients.

Implement the differentiable two-grid receiver in `model.py` and the transmitter in `adapter.py` in /workspace. Retain the supplied CUDA encoder and state. Each offline segment has a limited payload and the encoder has a per-call evaluation budget.

Read `CONTRACT.md` for the observation model, interfaces, accounting rules and acceptance criteria. `python3 smoke.py` checks the interface on one simple input.
""")
p=t/'environment/CONTRACT.md'
s=(old/'environment/CONTRACT.md').read_text()
s=s[:s.index('Only the transmitter')]+'''The transmitter sees two cascaded digital faults after conditioning. Sample indices i start at 0.

1. A register contributes an unmarked offset a[i]. Zero to six disjoint runs last 1–24 samples each. A run adds a constant from {−48, −32, −16, 16, 32, 48} µV. At least 28 samples with zero offset separate runs and protect each record end. Elsewhere a is zero.
2. The two interleaved sample lanes have complementary gain errors. Each 116-sample page p = floor(i/116) has a hidden state g[p] in {−2/16, −1/16, 0, 1/16, 2/16}. A page boundary may retain the state, swap the lanes or load a different calibration. Offset runs can cross page boundaries. Each row has its own four states.
3. The only observed trace is x[i] = float32((u[i] + a[i]) · (1 + (−1)^i · g[p])), rounded once without clipping. A fault-free row has zero offset and zero gain errors. Only the transmitter is responsible for the acquisition path.

Neither u, regime, run count, locations, amplitudes nor lane calibration is supplied. Prevalence, duration and persistence can change with recording conditions. Broad excursions and high-frequency bursts in u can be genuine. All 464 observed samples are available together. Rows are independent. Do not mutate inputs or use information from other rows, their order or previous calls.

'''+s[s.index('## Receiver'):]
s=s.replace('The convolutional and global attention modules must execute on CUDA.', '''Both signs count toward the same budget. The convolutional and global attention modules must execute on CUDA. Per pack call the supplied convolutional module must process exactly four [1,128] tokens per view and the supplied global encoder exactly one four-token sequence per view. Use positional CUDA float32 tensors for these calls. Do not create another encoder or invoke copies of these modules.''')
s=s.replace('No pooling or feature rescaling.', '''No pooling or feature rescaling.

A client may choose either electrode orientation after transmission. The client multiplies its entire trace by +1 or −1 **before** invoking the receiver. Each invocation of `receive` processes only the supplied orientation, returning the same two-grid shape. The one packet has to work for every combination of the two clients’ sign choices. No orientation metadata, retransmission or second packet is available.''')
s=s.replace("R0 and R48 measure feature distortion in the two views. Independently evaluate the receiver on u and on y cast to float32 before scaling. For each offset use 1,000,000 times the mean squared coordinate difference across its 4×16 outputs, with subtraction and accumulation in float64.", """R0 and R48 measure worst-polarity feature distortion at each grid offset o. For s in {+1, −1}, independently evaluate the receiver on float32(s·u) and float32(s·y), with the receiver's usual scaling. For this trace, offset and sign let E(o,s) equal 1,000,000 times the mean squared coordinate difference over the 4×16 outputs at o, subtracting and accumulating in float64. The squared contribution for offset o is max(E(o,+1), E(o,−1)). Take the maximum separately for each trace and offset **before** aggregation.""")
s=s.replace('Each regime pairs two recording conditions and has its own fault statistics.', 'Each regime pairs two recording conditions (32 traces each) and has its own fault statistics. Each quality batch contains 16 traces of each condition.')
p.write_text(s)
