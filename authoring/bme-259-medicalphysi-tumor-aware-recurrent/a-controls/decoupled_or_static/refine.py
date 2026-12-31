    def refine(self, data, pull, push):
        # Match centroids of thoracic soft tissue, excluding both masses.
        grid = self.transformer.grid
        weights = ((data[:,:2]>.29)*(1-data[:,2:]))[0,:,None]
        axes = (2,3,4)
        centers = (grid*weights).sum(axes,keepdim=True)/weights.sum(axes,keepdim=True).clamp_min(1)
        shift = (centers[:1]-centers[1:]).expand_as(pull)
        return push,shift
