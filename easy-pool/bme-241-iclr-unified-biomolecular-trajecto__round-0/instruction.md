# Recover motion in a partially observed helical assembly

A coarse molecular trajectory was recorded through a noisy generative process. Each record contains an encoded starting structure and an intermediate sample. The physical endpoint is missing. Whole helices can disappear or move together in the readout, and the coordinate system changes between records. A separate structural ensemble is available for each assembly.

Implement the conditional decoder in `/workspace/interpolant_matcher.py`. Return both vector fields required by the existing drift operator. Recover all four chains at every endpoint, preserving intermolecular contacts and the time course of internal motion. Your reconstruction must also agree with each record's observation frame and pass the geometry checks on every frame.

Read `/workspace/CONTRACT.md` for the precise interface, constraints, and scoring. You may add local helper modules. Work offline on two CPU cores. Run `cd /workspace && python3 smoke.py` to check the interface. The smoke example gives no estimate of reconstruction accuracy.
