    def condition(self, volume, noise):
        from scipy.spatial.distance import cdist
        P = self.forward_matrices[0]["P"].flatten(1).numpy()
        x = self.volume_to_vector(volume).flatten(1).numpy()
        y = np.linalg.solve(P @ P.T, P @ x.T).T

        # Masked isotropic convolution impulse responses, normalized on the brain.
        widths = np.geomspace(10., 30., 10)
        r2 = cdist(self.xyz, self.xyz, 'sqeuclidean')
        patches = np.exp(-.5*r2[None]/widths[:, None, None]**2).reshape(-1, len(r2))
        patches /= np.linalg.norm(patches,axis=1,keepdims=True)
        def project(field):
            return (patches @ field.transpose(1,0,2).reshape(len(r2),-1)).reshape(len(patches),-1,3)
        left, right = map(project, self.fields)
        # Heteroscedastic whitening. Separate row scale from the channel profile.
        sigma = noise.mean(1,keepdims=True)
        relative = (noise/sigma).mean(0)
        return y, sigma, relative, patches, left, right-left
