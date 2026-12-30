    @torch.inference_mode()
    def generate(self, packet):
        chan = packet['channels'].tolist()
        target = int(packet['target'])
        K = len(packet['atlas'])
        R = len(packet['probe'])
        slot = 3 if target in chan else target
        y = torch.zeros(K, 4, 64)
        y[:, chan] = torch.as_tensor(packet['atlas'], dtype=y.dtype)
        if slot == 3:
            y[:, target, packet['gap']] = -2.5
        y = y.repeat_interleave(R, 0)
        # Rows are receivers. No feedback into the observed streams.
        mask = torch.eye(4, dtype=torch.bool)
        mask[:, chan] = True
        block = (~mask).repeat_interleave(64, 0).repeat_interleave(64, 1)
        state = torch.from_numpy(packet['probe']).repeat(K, 1)
        trajectory = [state]
        for t, nxt in zip([48,40,32,24,16,8], [40,32,24,16,8,0]):
            y[:, slot] = state
            signal = self.diffmodel(y.view(-1, 1, 256), torch.tensor([t]), block,
                                    mode=slot, borrow_mode=target)[:, 0]
            at, an = self.alpha[t], self.alpha[nxt]
            residual = (state - float(at**.5)*signal)/float((1-at)**.5)
            state = float(an**.5)*signal + float((1-an)**.5)*residual
            trajectory.append(state)
        return torch.stack(trajectory, 1).reshape(K, R, 7, 64).numpy()

    def reconstruct(self, packet):
        from telemetry import recover
        return recover(packet), self.generate(packet)
