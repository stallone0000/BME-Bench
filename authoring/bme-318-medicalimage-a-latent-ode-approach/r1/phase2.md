### Displacement phase stream

A second readout samples the unblended displacement D(t) on the same six clocks. This is a phantom model of displacement encoding on registered surface points. Coordinates, axes and displacement signs use the fixed scanner frame. The tracker artefacts above do not enter this readout.

For each slice, an independent unmarked reference change divides the nominal frames into two contiguous packets, each at least three frames long. Packet boundaries are shared across channels and chambers within the slice. Either subtraction order is possible in each packet, giving one hidden sign p in {−1,+1} for all three channels. The two signs can coincide. Each packet has its own unknown additive reference b per channel in [−P/2,P/2] mm. Each slice also has a spatial background gradient (g,h) per channel, constant across both packets. Typical coefficient standard deviations are 0.35–0.48 mm. All these background terms are shared across chambers.

For row a of the supplied slice axes matrix, with corresponding period P in [3.4,5] mm and end-diastolic vertex coordinates (x,y,z) in mm, the measured radians are

`2π wrap((p dot(a,D(t)) + b + g x/50 + h y/28 + ε) / P)`,

where `wrap(u) = u − floor(u + 0.5)`. The sign acts on displacement alone. The three rows are orthonormal. Before wrapping, independent Gaussian noise has typical standard deviation 0.14–0.215 mm. Some slice frames have additional common shifts per channel of up to half a period, and individual samples can have gross additive errors up to 2.5 mm. Phase fades can erase individual components or both the angular and channel coverage of a whole contour. Phase and contour coverage need not coincide. Only the synchronized motion and slice clocks are scored. Packet variables, tracker settings and acquisition regime labels are unavailable.

### Evaluation calls

Alongside the scored cohort are five additional examinations subject to the same interface and hard limits only. These cover clean calibration, heart-rate and sampling extremes, heavy loss of a slice's frames and a changed nominal mean. Calibration and boundary inputs may have no view sharing, no other artefacts or only point noise, and may lack the entire phase stream (all NaN). Six cohort examinations are repeated out of order on the same encoder. The maximum absolute change in either output must be strictly below 1e−9. There is no per-case feedback.

