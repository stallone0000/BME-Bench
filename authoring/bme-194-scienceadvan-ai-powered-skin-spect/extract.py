import hashlib, zipfile, io, torch
with zipfile.ZipFile('model.zip') as z:
    files=sorted(z.namelist(),key=str.lower)
    folder=hashlib.sha256(''.join(hashlib.sha256(z.read(f)).hexdigest() for f in files).encode()).hexdigest()
    print(folder)
    assert folder=='f911f6413222a584e6e3dfd45deafda2f20784686f6c21f2f0aed5292e1b651f'
    data=z.read(next(f for f in files if f.endswith('fold_0/last.ckpt')))
    print(hashlib.sha256(data).hexdigest())
    weights=torch.load(io.BytesIO(data),map_location='cpu',weights_only=True)['state_dict']
    print(list(weights)[:12],list(weights)[-14:])
    import timm
    print(timm.__version__)
    net=timm.create_model('resnest14d', in_chans=100, num_classes=2)
    print(list(net.state_dict())[:12],list(net.state_dict())[-12:])
    pars={k.removeprefix('model.architecture.encoder.').replace('model.architecture.classification_head.3.', 'fc.'):v for k,v in weights.items() if k.startswith(('model.architecture.encoder.', 'model.architecture.classification_head.'))}
    print(net.load_state_dict(pars))
    with open('frozen.bin','wb') as out:
        for val in net.state_dict().values():
            out.write(val.contiguous().numpy().tobytes())
    torch.set_num_threads(2)
    with torch.inference_mode():
        y=net.eval()(torch.full((2,100,224,224),.01))
        print(y)
