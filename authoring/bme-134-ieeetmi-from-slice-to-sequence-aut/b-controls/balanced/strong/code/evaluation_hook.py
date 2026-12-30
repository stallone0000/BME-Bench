"""Single-direction volume inference, continuous box output."""
import numpy as np
import torch
from decoder import Decoder


@torch.inference_mode()
def _track_volume_single_direction(model, slice_data_list, spacing, blur):
    obj_count = 0
    segment_results_by_slice = {}
    tracking_query_list = []
    tracking_points = []
    tracking_obj_ids = []
    paths = {}
    result = []
    for slice_idx, hu, proposals in slice_data_list:
        track_num = len(tracking_obj_ids)
        if len(tracking_query_list) == 0:
            if not len(proposals):
                continue
            outputs = model(hu, proposals, spacing, blur)
        else:
            prev_track_queries = torch.stack(tracking_query_list, dim=0)
            prev_track_points = torch.stack(tracking_points, dim=0)
            outputs = model(hu, proposals, spacing, blur,
                            track_queries=prev_track_queries.unsqueeze(dim=0),
                            track_points=prev_track_points.unsqueeze(dim=0))
        boxes, scores, curr_queries, curr_points, affinity = outputs
        curr_track_queries, next_queries = curr_queries[:track_num], curr_queries[track_num:]
        curr_track_points, next_points = curr_points[:track_num], curr_points[track_num:]
        rows = np.column_stack([boxes.numpy(), scores.numpy()]).astype(float)
        old = [np.array(paths[i]) for i in tracking_obj_ids]
        parents = np.asarray(associate(old, rows.copy(), affinity.copy(), spacing))
        if parents.shape != (len(rows),) or parents.dtype.kind not in 'iu':
            raise ValueError('invalid assignment')
        tracking_query_list, tracking_points = [], []
        previous, tracking_obj_ids = tracking_obj_ids, []
        segment_results_by_slice[slice_idx] = {}
        for k, parent in enumerate(parents.tolist()):
            if parent == -2:
                continue
            x,y,X,Y,s = rows[k]
            h,w = hu.shape
            if not (0 <= x < X <= w and 0 <= y < Y <= h and 0 <= s <= 1):
                raise ValueError('invalid retained section')
            if k < track_num and parent != k:
                raise ValueError('redirected track')
            if parent == -1:
                obj_count += 1
                oid = obj_count
                paths[oid] = []
            elif 0 <= parent < track_num:
                oid = previous[parent]
            else:
                raise ValueError('invalid predecessor')
            if oid in tracking_obj_ids:
                raise ValueError('branched identity')
            if k < track_num:
                query, point = curr_track_queries[k], curr_track_points[k]
            else:
                query, point = next_queries[k-track_num], next_points[k-track_num]
            segment_results_by_slice[slice_idx][oid] = (boxes[k], scores[k].item())
            tracking_query_list.append(query)
            tracking_points.append(point)
            tracking_obj_ids.append(oid)
            paths[oid].append([slice_idx,x,y,X,Y,s])
        if len(tracking_obj_ids) > 48:
            raise ValueError('too many live queries')
    series = tuple(np.asarray(p) for p in paths.values())
    for oid, path in paths.items():
        history = np.array(path)
        refined = finish(history.copy(), spacing, tuple(p.copy() for p in series))
        if refined is None:
            continue
        refined = np.asarray(refined, dtype=float)
        if refined.shape != (len(path),4) or not np.isfinite(refined).all():
            raise ValueError('invalid finalization')
        if np.max(np.abs(refined-history[:,1:5])) > 2:
            raise ValueError('excessive correction')
        result.extend([[oid,int(z),*b] for z,b in zip(history[:,0],refined)])
    return np.asarray(result,dtype=float).reshape(-1,6)


# === EDIT BELOW ===
from scipy.optimize import linear_sum_assignment

def associate(old,rows,affinity,spacing):
    out=np.full(len(rows),-2)
    ctr=(rows[:,:2]+rows[:,2:4])/2
    valid=[]
    for i in np.argsort(-rows[:,4]+(np.arange(len(rows))<len(old))*0.15):
        x,y,X,Y,s=rows[i]
        if s<.25 or not (0<=x<X<=144 and 0<=y<Y<=120): continue
        if all(np.linalg.norm(ctr[i]-ctr[k])>3.2 for k in valid):
            valid.append(i)
    cost=np.full((len(old),len(valid)+len(old)),6.)
    for j,path in enumerate(old):
        last=path[-1,1:5]
        center=(last[:2]+last[2:])/2
        # Model selection on squared observed diameter versus ellipsoid phase.
        if len(path)>=3:
            widths=path[:,3:5]-path[:,1:3]
            k=len(path)
            lengths=np.arange(k,10)[:,None,None]
            phase=np.linspace(-.25,.25,11)[None,:,None]
            profile=np.sqrt(1-((2*np.arange(k)+1+2*phase)/lengths-1)**2)
            coeff=np.einsum('ijk,kl->ijl',profile,widths)/(profile**2).sum(2)[:,:,None]
            error=((profile[:,:,:,None]*coeff[:,:,None,:]-widths)**2).mean((2,3))
            if k<9 and (error[0].min()+.025<error[1:].min() and widths[-1].mean()<widths[-2].mean()*.95):
                continue
        for m,i in enumerate(valid):
            if i<len(old) and i!=j: continue
            size=rows[i,2:4]-rows[i,:2]
            cost[j,m]=np.linalg.norm(ctr[i]-center)+.14*np.linalg.norm(size-last[2:]+last[:2])+.2*(1-affinity[j,i])
    for j,m in zip(*linear_sum_assignment(cost)):
        if m<len(valid) and cost[j,m]<6:
            out[valid[m]]=j
    for i in valid:
        if i>=len(old) and out[i]==-2: out[i]=-1
    return out

def finish(history,spacing,series):
    k=len(history)
    if not 3<=k<=9: return
    b=history[:,1:5]
    center=(b[:,:2]+b[:,2:])/2
    widths=b[:,2:]-b[:,:2]
    t=np.arange(k)-(k-1)/2
    f=np.sqrt(1-(2*(t+np.linspace(-.25,.25,101)[:,None])/k)**2)
    fits=f[:,:,None]*((f@widths)/(f*f).sum(1)[:,None])[:,None,:]
    err=((fits-widths)**2).mean((1,2))
    if err.min()>1.: return
    size=.3*widths+.7*fits[err.argmin()]
    # Project each track off its intercept and slope, then solve for
    # shared translations with minimum norm in the two gauge directions.
    design=[]
    residual=[]
    for track in series:
        if len(track)<3: continue
        z=track[:,0].astype(int)
        line=np.stack([np.ones(len(z)),z],axis=1)
        projector=np.eye(len(z))-line@np.linalg.pinv(line)
        design.append(projector@np.eye(18)[z])
        residual.append(projector@((track[:,1:3]+track[:,3:5])/2))
    motion=np.linalg.lstsq(np.vstack(design),np.vstack(residual),rcond=1e-8)[0]
    offsets=motion[history[:,0].astype(int)]
    line=np.stack([np.ones(k),t],axis=1)
    center=offsets+line@np.linalg.lstsq(line,center-offsets,rcond=None)[0]
    return b+np.clip(np.c_[center-size/2,center+size/2]-b,-2,2)
