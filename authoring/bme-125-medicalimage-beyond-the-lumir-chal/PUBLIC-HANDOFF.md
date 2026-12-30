# Public handoff

For task `bme-125-medicalimage-beyond-the-lumir-chal`, the following 8 files form the public surface. Paths are relative to the task root. Verify the fenced list with `sha256sum -c` from there.

```text
22e7d7adb054172fc81bcc8abde67432b373121211500441993a8c02b3d00ac6  environment/CONTRACT.md
ed252e6b1b037238fd237acf5cd61a8a0ab93dcaa4181bb630375042ed961e3e  environment/Dockerfile
b9dbcc6c9c29585f4052f280ffa6af52a0f261c4019c06feef4169b8249e2002  environment/LICENSE
7ad5fc74cca429b55485446859fcf189b508372dae6bb869aa0da4416f264f9d  environment/geometry.py
8f1092d8c3a14aa053445f5910cb0f368b6f546fd615b51cc2786f0f72d49fe1  environment/registration.py
2150a3eda4bc52422cd70e97e2e4b226959beb5ea1e0d3d23d605461e953c352  environment/smoke.py
86599460cbd90c42fc081a335d7d7c8756334bdb9200284011ab1bafc800ebd9  instruction.md
dce9a65f796a3136de66a5f5b167bd2312d34f6d031fc09986bd08e11d2dbfc6  task.toml
```

The public files were reviewed for identifying text. A recursive scan also covered all 15 task files including tests and solution. No paper title, named author, venue, paper identifier, upstream link, personal username, internal group, machine name, shared path or mirror string was found. The mandatory MIT notice is preserved verbatim with its organizational copyright. No private source record, fixture archive, model weights, control scripts, cached bytecode or symlinks are included. Only one synthetic interface check ships in the image. The CPU build uses the authorized base, root runtime and no accelerator reservation.
