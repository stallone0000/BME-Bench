from pathlib import Path
p=Path('environment/evaluator.py')
s=p.read_text().replace('self, batch: Dict[str, Any]', 'self, batch: Dict[str, Any], exchange=None')
s=s.replace('        # Generate pseudo', '''        if hasattr(self.model, "condition_on_wrist"):
            z_ctx = self.model.condition_on_wrist(z_ctx, batch["sweeps"], batch["encoder"])

        # Generate pseudo''')
s=s.replace('        # Start from last', '''        if exchange:
            exchange.plan(guidance)
        # Start from last''').replace('            direction_logits, magnitude =', '''            sample = exchange.read(B) if exchange else batch["live"][:, k].clone()
            if hasattr(self.model, "observe_load"):
                z_ctx = self.model.observe_load(z_ctx, sample, active_mask.clone())
            direction_logits, magnitude =''')
s=s.replace('            predicted.append(next_pos)','''            predicted.append(next_pos)
            if exchange:
                exchange.commit(next_pos * next_pos.new_tensor([1263, 901]), trace[-1])''')
p.write_text(s)
p=Path('environment/stream.py')
s=p.read_text().replace('for rgb, xy, conf, bank, probe, displacement in records:', 'for rgb, xy, conf, bank, probe, displacement, *_ in records:')
s=s.replace('    return batch','''    for field, index in (("sweeps",6), ("encoder",7)):
        batch[field] = torch.nn.utils.rnn.pad_sequence(
            [torch.Tensor(rec[index]).transpose(0,1) for rec in records], batch_first=True).transpose(1,2)
    if len(records[0]) == 9:
        batch["live"] = torch.nn.utils.rnn.pad_sequence(
            [torch.Tensor(rec[8]) for rec in records], batch_first=True)
    return batch


class Exchange:
    """One complete plan, then one irreversible reply per load packet."""
    def plan(self, guidance):
        sys.stdout.buffer.write(guidance.contiguous().numpy().tobytes())
        sys.stdout.buffer.flush()

    def read(self, size):
        data = sys.stdin.buffer.read(size * 10 * 4 * 4)
        return torch.from_numpy(np.frombuffer(data, 'f').copy().reshape(size,10,4))

    def commit(self, pixels, trace):
        self.plan(torch.cat((pixels,trace),1))
''')
s=s[:s.index('            result =')].replace('range(6)','range(8)').replace('files),6','files),8')+'''            policy._rollout_batch(make_batch(items), Exchange())
'''
p.write_text(s)
p=Path('environment/smoke.py')
p.write_text(p.read_text().replace('with torch.inference_mode():','record += np.zeros((24,17,10,4)), np.zeros((24,17,3)), np.zeros((12,10,4))\nwith torch.inference_mode():'))
