    # scatter around each window's own mean
    offset = mean.unfold(0,width,1)
    offset = offset-offset.mean(-1,keepdim=True)
    within = blocks * (sd.unsqueeze(1)*sd.unsqueeze(2))
    total = within.unfold(0,width,1).sum(-1) + offset @ offset.mT
    norm = total.diagonal(dim1=-2,dim2=-1).sqrt()
    return total/(norm.unsqueeze(1)*norm.unsqueeze(2))
