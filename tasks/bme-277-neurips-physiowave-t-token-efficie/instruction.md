# Repair a split-clock EEG recorder

A recorder packs four seconds of scalp potentials into half-second packets. Some electrodes restart on a different clock after calibration. Packet loss is flagged, but intermittent contact faults are not. Restore all channels on the master clock and estimate per-window delays and the reliability of each received packet. A reconstruction can look smooth while erasing a brief rhythm, shifting its phase, or spreading an electrode transient to neighboring channels.

Extend the supplied multiscale front end in `/workspace/frontend.py` at `Mixer.decode`. Keep the frozen portion intact. You may add local helper modules. The offline verifier calls the front end directly and measures waveform recovery, synchronization, multiscale shape and contact reliability against independent signal phantoms. Every pooled limit and every regime ceiling must hold.

Read `/workspace/CONTRACT.md` for conventions, input and output ranges and scoring. Run `python3 smoke.py` from `/workspace` to check the interface. This is signal reconstruction research on simulated recordings. No patient decisions are involved.
