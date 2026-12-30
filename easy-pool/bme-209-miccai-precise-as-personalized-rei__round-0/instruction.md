A portable ultrasound service has four possible cine acquisitions per exam. A failed clip costs time, moving the probe changes the next acoustic window, and the patient group is unknown at the bedside. The installed reader can classify a partial study only after its masking path is repaired.

In `/workspace/afa/study.py` and `/workspace/afa/exam.py`, implement a controller that chooses the next view, releases the frozen reader’s grade or refers the study for definitive assessment. Supply an auditable probability model for every ordered acquisition history. Your controller must serve three patient mixes under each scanner profile while meeting safety, diagnostic error, referral and scan-time limits.

Read `/workspace/CONTRACT.md` for the interfaces, scoring rules and tolerances. Keep the provided reader and its weights fixed. Work offline on CPU. Run `python3 smoke.py` from `/workspace` for an interface check only. The verifier loads the two modules directly. Separate executables and precomputed answer files are ignored.

This is a simulation benchmark. Its operating limits have no clinical authority.
