sed -i '/if __debug__ and False:/,+1c\    if False:\n        np.savez("/tmp/bundle_debug.npz", state=state, goal=goal, gain=gain)' recovery.py
sed -i 's/    if False:/    if True:/' recovery.py
