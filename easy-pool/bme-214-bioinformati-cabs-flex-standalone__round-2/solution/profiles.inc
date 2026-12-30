    def profiles(self, probabilities):
        x = self.coordinates.reshape(-1,len(self.template),3)
        mu = (probabilities @ x.reshape(len(x),-1)).reshape(-1,len(self.template),3)
        centered = x[None] - mu[:,None]
        rmsf = np.einsum('sf,sfi->si', probabilities, np.linalg.norm(centered, axis=-1))
        gram = centered @ centered.swapaxes(-2,-1)
        cov = np.einsum('sf,sfij->sij',probabilities, gram)
        return mu,rmsf,cov
