import torch
from cbct4d.dataset.cameras import Camera


def loadCam(args, uid, cam_info):
    gt_image = torch.from_numpy(cam_info.image)[None].float()
    return Camera(
        colmap_id=cam_info.uid,
        scanner_cfg=cam_info.scanner_cfg,
        R=cam_info.R,
        T=cam_info.T,
        angle=cam_info.angle,
        mode=cam_info.mode,
        FoVx=cam_info.FovX,
        FoVy=cam_info.FovY,
        image=gt_image,
        image_name=cam_info.image_name,
        uid=uid,
        t=cam_info.t,
        data_device=args.data_device,
    )


def cameraList_from_camInfos(cam_infos, args):
    return [loadCam(args, uid, c) for uid, c in enumerate(cam_infos)]
