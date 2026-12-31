# Restore two-axis forearm control

A rehabilitation lab wants to reuse forearm decoder weights across people without transmitting anyone's recordings. The same electrodes can carry useful directional activity in guided practice and disruptive movement artifacts when the support comes off. New users also have much less practice in some directions than others.

Complete the local and server updates in `/workspace/fl_sim_client.py` and `/workspace/fl_sim_server.py`. Learn a shared velocity decoder from eight donor devices. Adapt it on each new device from a single assisted recording. Both the shared and personal decoders drive unseen closed-loop tracking trials. Keep the transmitted models consistent across donors while preserving useful movement, controlling velocity errors and avoiding abrupt cursor motion.

Read `/workspace/CONTRACT.md` for the frozen interfaces, units, score and safety limits. Run `python3 smoke.py` from `/workspace` for an interface check. The simulator calls the installed classes directly. Leave your implementation in place and use only offline CPU resources.
