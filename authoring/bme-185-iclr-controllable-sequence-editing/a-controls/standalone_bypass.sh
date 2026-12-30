bash /solution/solve.sh
sed -i '/^      return rollout(self, batch, edits, False)/c\      from model import load_model\n      return rollout(load_model(), batch, edits, False)' model.py
