# Dual-arm instrument transfer rehearsal

Repair the perception and motion stages in the offline surgical transfer simulator in `/workspace`. Two seven-joint arms carry instruments through overlapping workspaces. The nominal transfer can drive the wrists into one another or into moving obstacles. Your input includes synchronized, imperfect depth recordings of the rehearsal.

Implement `reconstruct` in `functions/env_closest_point.py` and `CollisionOptimizeSolver.solve` in `functions/collision_optimizer.py`. Produce both obstacle tracks and an executable coordinated trajectory. Keep the initial and final configurations of the rehearsal fixed. Preserve tracking and smoothness while respecting separation, joint and timing limits. The evaluator checks actual clearance against the underlying scene.

Read `CONTRACT.md` for the geometry, inputs, scoring and acceptance limits. You can add local helpers. The evaluator imports the two modules directly. Run `python3 smoke.py` for an interface check. Work offline on CPU.
