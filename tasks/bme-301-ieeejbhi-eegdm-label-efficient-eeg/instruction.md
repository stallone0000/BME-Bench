# Recover focal discharges from archived EEG features

A recorder retained short-window neural features from an eight-lead montage. For each subject, a calibration session also yielded two reference discharges and their scalp maps. The original recordings are unavailable. Recover the two focal spike-and-slow-wave contributions at the original sampling rate, including low-amplitude events, overlapping bursts and concurrent bilateral activity. Preserve faint discharges while suppressing false responses in quiet intervals. Ocular, cardiac and electrode transients can resemble the target.

Complete the downstream fusion stage in `/workspace/model/classifier.py` and the temporal readout in `/workspace/model/decoder.py`. The supplied encoder and checkpoint are fixed. Work offline on CPU. No external data, extra labels or downloads are needed.

Read `/workspace/CONTRACT.md` for the API, signal conventions, error measures and pass criteria. Run `python3 smoke.py` from `/workspace` to check the interface. The smoke test does not measure reconstruction quality.

All records are synthetic research phantoms. The outputs are for engineering evaluation only.
