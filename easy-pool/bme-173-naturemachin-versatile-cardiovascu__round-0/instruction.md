A bedside recorder transmits short, synchronized cardiac windows through a multiplexed link. The available leads vary by deployment. Packet averaging, transient contact loss and uncertain channel timing can turn a real beat change into an apparent sensor fault. The downstream waveform generator needs both the signal and its uncertainty.

Complete the inference core in `/workspace/engine.py`. Recover a distribution over calibrated beats for every packet and implement the missing conditional generation path of the supplied four-slot network. Support both restoration and cross-sensor synthesis. You may add local modules.

Read `/workspace/CONTRACT.md` for the recorder law, model conventions and acceptance limits. Work offline on CPU with the supplied frozen parameters. Run `python3 smoke.py` for a small interface check. The grader imports your library directly and evaluates the whole system on synthetic recordings. No training or external data is needed.
