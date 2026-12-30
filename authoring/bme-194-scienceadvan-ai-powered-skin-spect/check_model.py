import torch
from imaging import ImageModel, DatasetSuperpixelImage

torch.set_num_threads(2)
torch.manual_seed(17)
with torch.inference_mode():
    model=ImageModel().eval()
    data=torch.rand(2,224,224,100)
    data/=data.sum(-1,keepdim=True)
    _,result=model({"features":data})
    direct=model.model.architecture.encoder.model(data.permute(0,3,1,2))
    print("max logit difference", (result-direct).abs().max().item())
    torch.testing.assert_close(result,direct,rtol=1e-6,atol=1e-7)
    print("classifier",direct)
    image=torch.rand(10,12,100)
    y,x=torch.meshgrid(torch.arange(10),torch.arange(12),indexing="ij")
    mask=(y-5)**2+(x-6)**2<=16
    crop=DatasetSuperpixelImage(image,mask)[0]
    print("ROI", crop.shape,crop[0,0,0].abs().max().item(),crop[0,112,112].sum().item())
    assert crop[0,0,0].abs().sum()==0 and abs(crop[0,112,112].sum()-1) < 1e-6
