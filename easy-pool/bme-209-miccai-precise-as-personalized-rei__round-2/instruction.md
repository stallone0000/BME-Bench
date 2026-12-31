A portable echocardiography service can acquire up to four cine views with a shared probe and a serial feature processor. The operator has to commit to another view or end scanning while reports can still be pending. Probe load persists across planes, contact loss can leave the coupling layer impaired, and an unreadable acquisition still uses time and transmission energy.

Complete the masked frozen reader in `/workspace/afa/study.py` and implement `/workspace/afa/exam.py` for this service. A pending report can hide the actual transmission energy. Limit the expected remaining exposure at each intermediate decision, including after failed attempts. Supply an auditable joint law and one causal acquisition and disposition policy per scanner calibration. It must protect three unobserved patient mixes across the full motion range while meeting limits on released diagnoses, significant misses, referrals and turnaround time.

Read `/workspace/CONTRACT.md` for the complete specification. Work offline on CPU. Run `python3 smoke.py` from `/workspace` for an interface check only. The verifier imports the package directly.

This simulation and its limits have no clinical authority.
