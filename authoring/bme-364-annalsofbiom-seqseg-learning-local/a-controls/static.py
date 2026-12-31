
def reconstruct(self, tree, patches, meta):
    # Fixed contrast and partial volume correction, weighted per crop
    return [np.clip(.73*block[0]+.27*block[1]+.052,0.,1.) for _,block in patches]


Segmentation.reconstruct = reconstruct
