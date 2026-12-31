# Round 2 public handoff

The task root contains eight public files including the empty package initializer. The public workspace contains the fixed pipeline, contract and a shape-only smoke check. The task tree contains plain text with no symlinks. The identity and provenance scan passed.

The contract defines a single reference velocity reconstruction with two wrapped complex acquisitions. Each slab and channel has five unknowns. Spatial registration and velocity rotation are separate. The supplied fold map names a donor in the same section. The donor contributes before masking, even where neither acquisition recorded it directly. The fixed diagnostics and the two entry points are unchanged.

Use six evaluation groups with 80 scored vessels each. Check every section for flux and every reconstruction for speed and no slip. Independently evaluate graph diagnostics and compare the stages and repeated calls. All 42 ceilings below the scoring definitions in the contract match the verifier. Jet is the RMS normalized axial error on the six fastest reference interior points per section. Blind covers interior nodes missing both channels. All six errors must pass for each group and for the pooled mean.

## SHA-256

```text
3717d9d62f732c607e36b00c21dac75e627145486b56f681b6a11d1289ff395a  environment/CONTRACT.md
825456502bcfff995e791dc1b95ac9ec841b5d89f389d35362396efa4c85b3ca  environment/Dockerfile
1bd8e7230e21ab775cc4053cfa89b44eee7e6d573b9406860daeef83419a9439  environment/main.py
ddf0009b22e417ae3c15b454b7ed9ed81d0ee62ce1c30991caa4d3c5b16ce0ea  environment/smoke.py
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  environment/transforms/__init__.py
53f49a5b4b275ef4b3794daeee57e04807a1abe5693b9b2f3021db457e02be32  environment/transforms/fem.py
2191e63469f3079547dcd85504f04a5d79ecdad0ebb23e2f06da703c25d4c68d  instruction.md
e83b568799ceb96f449d214bfbd759a19254425a3aa75b6e38b6cca83b26c100  task.toml
```
