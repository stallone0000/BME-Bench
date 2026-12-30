# Public handoff

The public payload consists of the following files, hashed relative to the task root. The Docker build copies only the runtime files into the workspace. There is one stationary interface smoke test. No phantom generator, hidden measurements, reference implementation or control is in the build context.

All public files and the private solution payload under the task root were checked for the seed title, names, project and method identifiers, venue, paper identifiers, repository links, host strings, usernames, shared paths and mirror names. Zero provenance or anonymity leaks found. The Apache license and neutral third-party software attribution are retained. No symlinks, binary assets, compressed archives or generated caches are present in the task.

## SHA-256

```text
23303c590c242ba5f8eecef35eec71e5816d93e5ccf3b6316b26af4583bfa4f3  environment/CONTRACT.md
110f92fe4c968df0085e7a5ce78e281ce6880f3a617f380c8cf1264abd101f75  environment/Dockerfile
c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4  environment/LICENSE
873cc842b5fc42ac1f0c7dc8c4e1758545e11459060032c3bad8c8d2d42ca76a  environment/NOTICE
93b2031a5fbcf52d230dd884c766be60dd149582ad816acc2452dc195a3678ac  environment/cardiac.json
10278dd6b9b8f87d7d07fee82e119715e492bdd993ebc2928263173bc871111f  environment/cine.py
88bc93013440e63a8b86d8a578813074d046d84d2565747586f639b9204cb229  environment/component.py
4d1dbff916b2a8d772a36efa2d5309ecb6ef6a98e191dd502aae86de6ebc9311  environment/smoke.py
e3e1fbf85d6740dc70d32dad4aa496dce5c3fa679b002c42e5a8ced8426eb303  instruction.md
dce9a65f796a3136de66a5f5b167bd2312d34f6d031fc09986bd08e11d2dbfc6  task.toml
```
