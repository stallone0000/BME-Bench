    def forward(self, frame):
        import numpy as np
        y = np.zeros((90,6))
        y[[standard_1020.index(n) for n in frame['names']]] = frame['eeg']@frame['bank'].T/100
        probs = []
        for g,kernel in zip(self.levels,frame['kernels']):
            target = self.group_chans_by_mean(torch.tensor(y[None]),standard_1020,g)[0].numpy()
            atoms = frame['book']@((np.eye(6)+kernel.T)/2)
            j = np.argmin(((target[:,None]-atoms)**2).sum(-1),1)
            probs.append(np.eye(5)[j])
            y -= self.expand_chans_by_copy(torch.tensor(atoms[j][None]),g,self.levels[-1])[0].numpy()
        p = np.vstack(probs)
        z = self.decode(p[None],frame['book'],frame['kernels'])
        return p, np.linalg.norm(z.reshape(90,3,2),axis=2)
