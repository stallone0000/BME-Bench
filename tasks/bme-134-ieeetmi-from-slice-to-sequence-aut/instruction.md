Repair the inference heads of an offline CT lymph-node measurement system in `/workspace`. A frozen encoder supplies noisy slice proposals. The current decoder copies their geometry and the association stage drops every object. Produce one coherent sequence of tight axial boxes per node, including its small end sections. Avoid reporting vessels and counting the same tissue twice.

Implement the editable parts of **both** `decoder.py` and `evaluation_hook.py` in place. The existing inference core owns query propagation and identities. Leave its protected code and `box_ops.py` intact. There is no command-line submission or external model. Use deterministic CPU code with the installed packages.

Read `CONTRACT.md` for the image model, callback interfaces, causal restrictions, geometric conventions and all acceptance criteria. The verifier scores the installed modules together on unseen volumes. Run `python3 smoke.py` from the workspace to check the interface. It does not assess accuracy.

This is a phantom engineering benchmark. Outputs are for numerical evaluation only.
