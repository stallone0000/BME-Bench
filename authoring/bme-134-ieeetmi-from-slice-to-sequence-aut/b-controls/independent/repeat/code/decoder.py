# Copyright (c) 2022 IDEA. All Rights Reserved.
# Licensed under the Apache License, Version 2.0. See LICENSE.
# Modified for fixed-weight, single-scale CPU inference.
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from box_ops import inverse_sigmoid, box_postprocess


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden_dim = 16
        self.self_attn = nn.MultiheadAttention(16, 1)
        self.dropout2 = nn.Identity()
        self.norm2 = nn.Identity()
        self.bbox_embed = [nn.Identity()]
        # Analytic positional projections for a local receptive field.
        with torch.no_grad():
            w = self.self_attn.in_proj_weight
            w.zero_()
            w[:2,:2] = torch.eye(2) * (2/3)
            w[2,6] = 4
            w[16:18,:2] = torch.eye(2) * (2/3)
            w[18,5] = 1
            w[32:36,:4] = torch.eye(4)
            self.self_attn.out_proj.weight.copy_(torch.eye(16))

    @staticmethod
    def with_pos_embed(tensor, pos):
        return tensor if pos is None else tensor + pos

    def layer(self, tgt, tgt_query_pos, self_attn_mask):
        if self.self_attn is not None:
            q = k = self.with_pos_embed(tgt, tgt_query_pos)
            tgt2 = self.self_attn(q, k, tgt, attn_mask=self_attn_mask)[0]
            tgt = tgt + self.dropout2(tgt2)
            tgt = self.norm2(tgt)
        return tgt

    def pred_box(self, reference, hs, ref0=None):
        """
        :param reference: reference box coordinates from each decoder layer
        :param hs: content
        :param ref0: whether there are prediction from the first layer
        """
        device = reference[0].device

        if ref0 is None:
            outputs_coord_list = []
        else:
            outputs_coord_list = [ref0.to(device)]
        for dec_lid, (layer_ref_sig, layer_bbox_embed, layer_hs) in enumerate(zip(reference[:-1], self.bbox_embed, hs)):
            layer_delta_unsig = layer_bbox_embed(layer_hs).to(device)
            layer_outputs_unsig = layer_delta_unsig + inverse_sigmoid(layer_ref_sig).to(device)
            layer_outputs_unsig = layer_outputs_unsig.sigmoid()
            outputs_coord_list.append(layer_outputs_unsig)
        outputs_coord_list = torch.stack(outputs_coord_list)
        return outputs_coord_list

    def forward(self, hu, proposals, spacing, blur, track_queries=None, track_points=None):
        h, w = hu.shape
        scale = torch.tensor([w,h,w,h],dtype=torch.float32)
        self.num_queries = len(proposals)
        output_memory = F.pad(torch.as_tensor(proposals)[None], (0,11))
        enc_outputs_coord_unselected = inverse_sigmoid(output_memory[:,:,:4] / scale)
        enc_outputs_class_unselected = output_memory[:,:,4:5]
        topk = self.num_queries
        topk_proposals = torch.topk(enc_outputs_class_unselected.max(-1)[0], topk, dim=1)[1]
        refpoint_embed_undetach = torch.gather(enc_outputs_coord_unselected, 1,
                                               topk_proposals.unsqueeze(-1).repeat(1, 1, 4))

        tgt_undetach = torch.gather(output_memory, 1,
                              topk_proposals.unsqueeze(-1).repeat(1, 1, self.hidden_dim))
        if track_queries is not None and track_points is not None:
            assert len(track_queries) == len(track_points) or  (bs, num_tracking, 4)
            refpoint_embed_undetach = torch.cat([track_points.transpose(0, 1),refpoint_embed_undetach.transpose(0, 1)]).transpose(0, 1)
            tgt_undetach = torch.cat([track_queries.transpose(0, 1),tgt_undetach.transpose(0, 1)]).transpose(0, 1)
            num_queries = self.num_queries + track_queries.shape[1]
        else:
            num_queries = self.num_queries

        refpoint_embed = refpoint_embed_undetach.detach()
        tgt = tgt_undetach.detach().clone()
        tgt_mask = torch.zeros(num_queries, num_queries, dtype=torch.bool)
        gain = torch.full((1,num_queries,1),0.14)
        tgt[:,:,5] = -tgt[:,:,:2].square().sum(-1)/18 + 2*tgt[:,:,4]
        tgt[:,:,6] = 1.
        if track_queries is not None:
            tgt_mask[track_queries.shape[1]:,:track_queries.shape[1]] = True
            tgt[:,:track_queries.shape[1],5] -= 2
            gain[:,:track_queries.shape[1]] = 0.58
        hs = self.layer(tgt.transpose(0,1), None, tgt_mask).transpose(0,1)
        ref = refpoint_embed.sigmoid()
        aligned = ref + gain * (hs[:,:,:4] - 2*tgt[:,:,:4])/scale
        anchors = self.pred_box([ref, None], [inverse_sigmoid(aligned)-refpoint_embed])[0][0]*scale
        offsets = torch.cartesian_prod(*[torch.tensor([-.4,0,.4])]*2)
        grid = anchors[:,None,:2] + anchors[:,None,2:] * offsets
        sampled = F.grid_sample(torch.as_tensor(hu)[None,None], 2*grid[None]/scale[:2]-1,
                                padding_mode='border', align_corners=False)[0,0]
        context = torch.cat([tgt[0,:,4:5], sampled],dim=1)
        rows = np.asarray(refine(hu.copy(), anchors.numpy().copy(), context.numpy().copy(), spacing, blur),
                          dtype=np.float64)
        if rows.shape != (num_queries,5) or not np.isfinite(rows).all() or (abs(rows)>1e5).any():
            raise ValueError('invalid head')
        raw = torch.from_numpy(rows).float()
        curr_points = inverse_sigmoid(raw[:,:4]/scale)
        curr_queries = torch.cat([curr_points.sigmoid()*scale,raw[:,4:5],tgt[0,:,5:7],sampled],dim=1)
        affinity = torch.empty((0,num_queries))
        if track_queries is not None:
            def project(q):
                patch = q[:,7:]
                return F.normalize(torch.cat([q[:,2:4], (patch-patch.mean(1,keepdim=True))/4],dim=1),dim=-1)
            prev_contrast_queries = project(track_queries[0])
            cur_contrast_queries = project(curr_queries)
            sim_pred_logits = torch.matmul(prev_contrast_queries, cur_contrast_queries.T) / 0.25
            affinity = sim_pred_logits.sigmoid()
        boxes = box_postprocess(curr_points.sigmoid(), h, w)
        return boxes, raw[:,4], curr_queries, curr_points, affinity.numpy()


# === EDIT BELOW ===
from scipy.special import ndtr

# Local joint estimation of the edge, its eccentricity and the background.
def refine(hu, anchors, context, spacing, blur):
    H,W = hu.shape
    # Estimate additive detector bands across the full field, excluding
    # bright structures on a second pass to avoid their line shadows.
    residual = hu.astype(float)
    for axis in (0,1):
        residual -= np.median(residual,axis=axis,keepdims=True)
    background = np.abs(residual)<14
    for axis in (0,1):
        residual -= (residual*background).sum(axis,keepdims=True)/background.sum(axis,keepdims=True).clip(1)
    hu = residual
    q = anchors.astype(float)
    x,y,a,b = q.T.copy()
    a = np.clip(a/2,2,9)
    b = np.clip(b/2,2,9)
    shear = np.zeros_like(x)
    oy,ox = np.mgrid[-10:11,-10:11].reshape(2,-1)
    X = np.clip(x.astype(int)[:,None]+ox,0,W-1)
    Y = np.clip(y.astype(int)[:,None]+oy,0,H-1)
    v = hu[Y,X].astype(float)
    X,Y = X+.5,Y+.5
    dc = np.percentile(v,27,axis=1)
    amp = np.clip(np.percentile(v,94,axis=1)-dc,32,85)
    bx = np.zeros_like(x)
    by = np.zeros_like(x)
    diag = np.diag([40,40,60,60,3200,.8,.45,25,25])
    for it in range(8):
        dx,dy = X-x[:,None], Y-y[:,None]
        u,w = dx/a[:,None], dy/b[:,None]
        t = shear[:,None]
        den = 1-t*t
        gx = (u-t*w)/den
        gy = (w-t*u)/den
        r = np.sqrt(u*gx+w*gy+1e-6)
        f = (np.sqrt(a*b)/blur)[:,None]
        d = (1-r)*f
        soft = ndtr(d)
        prediction = dc[:,None]+bx[:,None]*dx+by[:,None]*dy+amp[:,None]*soft
        err = v-prediction
        edge = (amp[:,None]*.39894228)*np.exp(-.5*d*d)*f/r
        common = .5*r*(1-r)
        J = np.stack([edge*gx/a[:,None],edge*gy/b[:,None],
                      edge*(gx*u+common)/a[:,None],edge*(gy*w+common)/b[:,None],
                      edge*gx*gy,np.ones_like(v),soft,dx,dy],axis=1)
        weight = 1/(1+(err/(32 if it<3 else 28))**2)
        weight *= np.clip(1.4+d*.3,.03,1)
        # Suppress adjacent enhancing tissue that spills into the fit.
        weight[(d < -.8)&(err>18)] *= .12
        JW = J*weight[:,None,:]
        lhs = JW @ J.swapaxes(1,2) + diag
        rhs = (JW @ err[:,:,None])[:,:,0]
        rhs[:,4] -= 550*shear
        rhs[:,6] += .3*(55-amp)
        rhs[:,7] -= 75*bx
        rhs[:,8] -= 75*by
        delta = np.linalg.solve(lhs,rhs[...,None])[...,0]
        x += delta[:,0].clip(-1.4,1.4)
        y += delta[:,1].clip(-1.4,1.4)
        a = np.clip(a+delta[:,2].clip(-1.6,1.6),1.55,9)
        b = np.clip(b+delta[:,3].clip(-1.6,1.6),1.55,9)
        shear = (shear+delta[:,4]).clip(-.60,.60)
        dc += delta[:,5]
        amp = (amp+delta[:,6]).clip(12,95)
        bx = (bx+delta[:,7]).clip(-1.7,1.7)
        by = (by+delta[:,8]).clip(-1.7,1.7)
    rms = np.sqrt((err**2*weight).sum(1)/weight.sum(1))
    dist = np.hypot(x-q[:,0],y-q[:,1])
    score = (amp-1.3*rms-1.4*dist-4*np.abs(shear))/55
    score = np.clip(score+.04*context[:,0],0,1)
    score[(x<=a)|(x>=W-a)|(y<=b)|(y>=H-b)] = 0
    return np.column_stack((x,y,2*a,2*b,score))
