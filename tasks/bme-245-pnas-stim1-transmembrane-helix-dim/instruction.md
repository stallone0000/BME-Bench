# Where should the next pair of trajectories start?

A membrane simulation campaign needs to decide which two-helix configurations to restart. Short trajectories were collected under residual restraints and some jump records are incomplete. Longer trajectories ran with the restraints released, but the archive preferentially kept some kinds of outcomes. Both effects change between windows.

Extend the binary reaction-coordinate model in `/workspace/core/rcmodel.py` and its shooting-point selector in `/workspace/core/selector.py`. Estimate the association probability and equilibrium population of every interior configuration under released dynamics. Allocate the next pair of launches to a common starting site, balancing informative splits and coverage of reactive configurations within the available restart stock.

Read `/workspace/CONTRACT.md` for the observation model, interfaces, limits and permitted changes. Work offline on CPU. Run `python3 smoke.py` in `/workspace` for a shape check. The starter passes that check. Only the two extension regions are submitted.
